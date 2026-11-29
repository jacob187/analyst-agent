import type { FigureCheck } from "@/types";

const MARK_ATTR = "data-figure-mark";
// Figures inside these are quoted code or navigation, never prose to annotate.
const SKIP_SELECTOR = "code, pre, a";

const usd = (value: number) =>
  new Intl.NumberFormat("en-US", {
    style: "currency",
    currency: "USD",
    maximumFractionDigits: Number.isInteger(value) ? 0 : 2,
  }).format(value);

function tooltip(c: FigureCheck): string {
  const base = `${c.label}, ${c.fiscal_period}: ${usd(c.filing_value)} (${c.form} ${c.accession})`;
  return c.status === "mismatch" ? `${base} — the answer's figure differs` : base;
}

// Built with createElement/textContent only: check fields come from the server
// and must stay inert text, never parsed as HTML.
function buildMarker(c: FigureCheck): HTMLElement {
  const el = document.createElement("span");
  const tip = tooltip(c);
  el.setAttribute(MARK_ATTR, c.status);
  el.setAttribute("role", "img");
  el.setAttribute("aria-label", tip);
  el.title = tip;
  el.className = `ml-0.5 cursor-help select-none font-semibold ${
    c.status === "verified" ? "text-primary" : "text-amber-500"
  }`;
  el.textContent = c.status === "verified" ? "✓" : "⚠";
  return el;
}

/** How many times `text` occurs in the markdown `source` before `start`. */
function occurrenceBefore(source: string, text: string, start: number): number {
  let n = 0;
  for (
    let i = source.indexOf(text);
    i !== -1 && i < start;
    i = source.indexOf(text, i + text.length)
  ) {
    n++;
  }
  return n;
}

function textNodesOf(root: HTMLElement): Text[] {
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
  const nodes: Text[] = [];
  for (let n = walker.nextNode(); n; n = walker.nextNode()) nodes.push(n as Text);
  return nodes;
}

/**
 * Put a ✓/⚠ marker right after each checked figure in already-sanitized,
 * already-injected message HTML. Offsets in `checks` refer to the markdown
 * `source`, not the rendered text, so each figure is found by its `text`: the
 * n-th occurrence in the rendered text, where n is its occurrence rank in
 * `source`. Safe to call repeatedly on the same root (old markers are removed
 * first).
 */
export function applyFigureMarks(
  root: HTMLElement,
  checks: FigureCheck[],
  source: string
): void {
  root.querySelectorAll(`[${MARK_ATTR}]`).forEach((el) => el.remove());
  root.normalize();
  if (checks.length === 0) return;

  const nodes = textNodesOf(root);
  const starts: number[] = [];
  let full = "";
  for (const node of nodes) {
    starts.push(full.length);
    full += node.data;
  }

  const placements: { node: Text; offset: number; end: number; check: FigureCheck }[] = [];
  const seenEnds = new Set<number>();
  for (const check of checks) {
    if (!check.text) continue;
    const nth = occurrenceBefore(source, check.text, check.start);
    let from = -1;
    for (let i = 0; i <= nth; i++) {
      from = full.indexOf(check.text, from === -1 ? 0 : from + check.text.length);
      if (from === -1) break;
    }
    if (from === -1) continue;
    const end = from + check.text.length;
    if (seenEnds.has(end)) continue;

    // Nodes the match overlaps; skip the whole figure if any is code or a link.
    let endIdx = -1;
    let skip = false;
    for (let i = 0; i < nodes.length; i++) {
      const s = starts[i];
      const e = s + nodes[i].length;
      if (e <= from || s >= end) continue;
      if (nodes[i].parentElement?.closest(SKIP_SELECTOR)) skip = true;
      endIdx = i;
    }
    if (skip || endIdx === -1) continue;

    seenEnds.add(end);
    placements.push({
      node: nodes[endIdx],
      offset: end - starts[endIdx],
      end,
      check,
    });
  }

  // Back to front, so splitting a text node never shifts a placement still to do.
  placements.sort((a, b) => b.end - a.end);
  for (const { node, offset, check } of placements) {
    if (offset < node.length) node.splitText(offset);
    node.after(buildMarker(check));
  }
}
