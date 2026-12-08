import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";

// Plugin installs do not load the repo's CLAUDE.md, so the cost-safety skill carries
// the same rules. This keeps the two copies from drifting apart.
function costSafetyBlock(text: string): string {
  const start = text.indexOf("## COST SAFETY RULES");
  expect(start).toBeGreaterThanOrEqual(0);
  const end = text.indexOf("\n---\n", start);
  return (end === -1 ? text.slice(start) : text.slice(start, end)).trimEnd();
}

describe("cost-safety skill", () => {
  it("carries CLAUDE.md's COST SAFETY RULES verbatim", () => {
    const claudeMd = readFileSync("CLAUDE.md", "utf8");
    const skill = readFileSync("skills/cost-safety/SKILL.md", "utf8");
    expect(skill.startsWith("---\nname: cost-safety\n")).toBe(true);
    expect(skill).toContain(costSafetyBlock(claudeMd));
  });
});
