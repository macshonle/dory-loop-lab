// One Psychoscript invocation per process. Only JSONL protocol frames use stdout.
import { createHash } from "node:crypto";
import { readSync, writeSync } from "node:fs";
import { Host, Runtime } from "psychoscript";

process.env.TZ = "UTC";
const EPOCH = 1_700_000_000_000;
const FRAME_BYTES = 1 << 20;
const input = Buffer.allocUnsafe(FRAME_BYTES);
let pending = 0;

function receive() {
  // A pipe read can contain part of a UTF-8 character, or multiple frames.
  let start = 0;
  for (;;) {
    const end = input.subarray(0, pending).indexOf(10, start);
    if (end >= 0) {
      const line = input.toString("utf8", 0, end);
      input.copyWithin(0, end + 1, pending);
      pending -= end + 1;
      return JSON.parse(line);
    }
    if (pending === FRAME_BYTES) throw new Error("Frame too large");
    start = pending;
    const n = readSync(0, input, pending, FRAME_BYTES - pending, null);
    if (!n) throw new Error("Missing JSONL frame");
    pending += n;
  }
}

function send(frame) {
  const bytes = Buffer.from(JSON.stringify(frame) + "\n");
  if (bytes.length > FRAME_BYTES) throw new Error("Frame too large");
  for (let i = 0; i < bytes.length;) {
    i += writeSync(1, bytes, i, bytes.length - i);
  }
}

function seededGlobals(seed) {
  // Independent repeatable streams for fixtures. These UUIDs are not secrets.
  let numbers = 0, ids = 0;
  const draw = (stream, n) => createHash("sha256")
    .update(JSON.stringify([seed, stream, n])).digest();
  const math = Object.fromEntries(Object.getOwnPropertyNames(Math).map((key) => {
    const op = Math[key];
    return [key, typeof op === "function" ? Host.fn((args) => op(...args)) : op];
  }));
  math.random = Host.fn(() => draw("random", numbers++).readUIntBE(0, 6) / 2 ** 48);
  const randomUUID = Host.fn(() => {
    const b = draw("uuid", ids++);
    b[6] = (b[6] & 15) | 64;
    b[8] = (b[8] & 63) | 128;
    const h = b.toString("hex", 0, 16);
    return [h.slice(0, 8), h.slice(8, 12), h.slice(12, 16),
      h.slice(16, 20), h.slice(20)].join("-");
  });

  // Psychoscript 0.21.0 calls a constructible Host.fn identically for Date()
  // and new Date(). Both yield a facade with an ISO string JSON representation.
  // Keep native Date.prototype.constructor and the host clock out of the VM.
  const fixedDate = Host.fn((args) => {
    const d = args.length ? new Date(...args.slice(0, 7)) : new Date(EPOCH);
    const methods = { toString: () => d.toISOString() };
    for (const name of Object.getOwnPropertyNames(Date.prototype)) {
      if (/^(get|set)/.test(name) || ["valueOf", "toISOString", "toJSON",
        "toDateString", "toUTCString", "toTimeString"].includes(name)) {
        methods[name] = (...values) => d[name](...values);
      }
    }
    return methods;
  }, {
    constructible: true,
    properties: {
      now: Host.fn(() => EPOCH),
      UTC: Host.fn((args) => Date.UTC(...args.slice(0, 7))),
      parse: Host.fn(([s]) => Date.parse(s)),
    },
  });
  return { Math: math, Date: fixedDate, crypto: { randomUUID } };
}

const failure = (kind, message) => ({ ok: false, error: { kind, message } });
const over = () => failure("OutputLimitExceeded", "Output exceeded the byte limit.");

async function execute({ code, seed, split, tools, timeoutMs, maxOutputBytes, maxCalls }) {
  if (typeof code !== "string" || typeof split !== "string" || !Array.isArray(tools)
      || !(Number.isSafeInteger(seed) || typeof seed === "string")
      || !Number.isSafeInteger(timeoutMs) || timeoutMs < 1
      || !Number.isSafeInteger(maxOutputBytes) || maxOutputBytes < 1
      || !Number.isSafeInteger(maxCalls) || maxCalls < 0) {
    return failure("ProtocolError", "Invalid request or limits.");
  }
  const train = split === "train";
  let count = 0, stopped;
  const globals = seededGlobals(seed);
  for (const { name, idempotent } of tools) {
    if (typeof name !== "string" || !/^[a-zA-Z_$][\w$]*$/.test(name)
        || name in globals || typeof idempotent !== "boolean") {
      return failure("ProtocolError", "Invalid or duplicate tool.");
    }
    // No suspension or automatic retries. Both reads and writes cross exactly
    // once and in order. The caller records idempotence in the tool trace.
    globals[name] = Host.fn((args) => {
      if (++count > maxCalls) {
        stopped ??= failure("CallLimitExceeded", "Too many tool calls.");
      }
      if (stopped) throw Host.fail(stopped.error.kind, stopped.error.message);
      let reply;
      try {
        send({ type: "call", name, args });
        reply = receive();
        if (reply?.ok === true && Object.hasOwn(reply, "value")) return reply.value;
        if (reply?.ok !== false || typeof reply.message !== "string") {
          throw new Error("Invalid tool response");
        }
      } catch {
        stopped = failure("ProtocolError", "Invalid or oversized tool frame.");
        throw Host.fail(stopped.error.kind, stopped.error.message);
      }
      // Remove suggestions before a guest catch block can observe the failure.
      const hints = train && Array.isArray(reply.suggestions)
        ? reply.suggestions.filter((s) => typeof s === "string") : [];
      throw Host.fail("ToolError", reply.message, hints);
    });
  }
  const runtime = Runtime.make({
    limits: { timeoutMs, maxOutputBytes },
    globals: () => globals,
  });
  const result = await runtime.execute(code);
  // A caught limit error must not rescue an over-budget submission.
  if (stopped) return stopped;
  if (result.truncated) return over();
  if (result.ok) return { ok: true, value: result.value ?? null };
  const { kind, message, suggestions } = result.error;
  const error = { kind, message };
  if (train && suggestions?.length) error.suggestions = suggestions;
  // The VM's byte cap covers values and logs, but excludes diagnostics.
  if (Buffer.byteLength(JSON.stringify(error)) > maxOutputBytes) return over();
  return { ok: false, error };
}

try {
  const result = await execute(receive());
  send({ type: "result", ...result });
} catch {
  send({ type: "result", ...failure("ProtocolError", "Invalid or oversized request or result.") });
}
