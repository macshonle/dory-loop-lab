// Diagnostic only. The VM has already parsed the script with this Acorn version.
// Locate the actual failed identifier even when another use has the same name.
import { parse } from "acorn";
import { readFileSync } from "node:fs";

const { code, name, line, column } = JSON.parse(readFileSync(0, "utf8"));
const ast = parse(code, {
  ecmaVersion: "latest", sourceType: "script", locations: true,
  allowReturnOutsideFunction: true, allowAwaitOutsideFunction: true,
  allowImportExportEverywhere: true,
});

function missingCallee() {
  const stack = [ast];
  while (stack.length) {
    const node = stack.pop();
    if (node.type === "CallExpression") {
      let root = node.callee;
      while (root.type === "MemberExpression" || root.type === "ChainExpression") {
        root = root.type === "MemberExpression" ? root.object : root.expression;
      }
      if (root.type === "Identifier" && root.name === name &&
          root.loc.start.line === line && root.loc.start.column + 1 === column) return true;
    }
    for (const child of Object.values(node)) {
      if (Array.isArray(child)) {
        for (const item of child) if (item?.type) stack.push(item);
      } else if (child?.type) stack.push(child);
    }
  }
  return false;
}

process.stdout.write(missingCallee() ? "1" : "0");
