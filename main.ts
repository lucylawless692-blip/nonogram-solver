// Nonogram solver: exact line deduction + constraint propagation + depth-first search.
//
// How it works:
//   1. Every row and column clue is compiled into a small finite automaton whose
//      states describe "how much of the clue has been matched so far" (between
//      blocks, inside a block, or just after a block where a gap is forced).
//   2. Line deduction runs a forward and a backward reachability pass of that
//      automaton over the line's current cells. A cell that no accepting path
//      can fill is forced empty; a cell no accepting path can leave empty is
//      forced filled; if no accepting path exists at all the line contradicts.
//      This is exact: it finds every consequence of the line's clue alone.
//   3. Propagation applies line deduction to a worklist of lines until a fixed
//      point: every newly forced cell enqueues the line that crosses it.
//   4. When propagation stalls with cells still unknown, the solver searches:
//      it branches on an unknown cell of the most constrained line (fewest
//      unknowns), tries a value, propagates, and backtracks on contradiction.
//      The puzzles are guaranteed solvable, so the search always has a target.
//
// Determinism: the program reads no clock and no randomness. Search effort is
// metered in deterministic work units (line cells examined), never in time, so
// two runs on the same input produce byte-identical output. If a puzzle ever
// exhausted its work budget, the best partial grid seen (fewest unknowns) is
// answered instead, with unknown cells written empty.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

interface Puzzle {
  width: number;
  height: number;
  rowClues: number[][];
  colClues: number[][];
}

function parseClue(line: string): number[] {
  const t = line.trim();
  if (t === '' || t === '0') return [];
  return t.split(/\s+/).map(Number);
}

function readPuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const head = lines[0]!.trim().split(/\s+/).map(Number);
  const width = head[0]!;
  const height = head[1]!;
  const rowClues: number[][] = [];
  for (let y = 0; y < height; y++) rowClues.push(parseClue(lines[1 + y]!));
  const colClues: number[][] = [];
  for (let x = 0; x < width; x++) colClues.push(parseClue(lines[1 + height + x]!));
  return { width, height, rowClues, colClues };
}

// ---------------------------------------------------------------------------
// Line automaton
// ---------------------------------------------------------------------------
// State layout for a clue of k blocks (block lengths b[0..k-1]):
//   B0(j) = j            (0 <= j <= k): j blocks done, previous cell empty or
//                        the line start, so the next cell is free.
//   B1(j) = (k+1) + j    (0 <= j <= k): j blocks done, previous cell filled,
//                        so the next cell must be empty (the separator).
//   MID(j, r): inside block j with r of its cells filled (1 <= r < b[j]).
// Accepting states are B0(k) and B1(k): all blocks placed, line may end.

interface LineMachine {
  states: number;
  start: number;
  accept: Uint8Array;
  onFill: Int32Array;
  onEmpty: Int32Array;
}

function buildMachine(clue: number[]): LineMachine {
  const k = clue.length;
  const midBase: number[] = [];
  let total = 2 * (k + 1);
  for (let j = 0; j < k; j++) {
    midBase.push(total);
    total += Math.max(0, clue[j]! - 1);
  }
  const onFill = new Int32Array(total).fill(-1);
  const onEmpty = new Int32Array(total).fill(-1);
  const accept = new Uint8Array(total);
  const B0 = (j: number): number => j;
  const B1 = (j: number): number => k + 1 + j;
  const MID = (j: number, r: number): number => midBase[j]! + (r - 1);
  for (let j = 0; j <= k; j++) {
    onEmpty[B0(j)] = B0(j);
    if (j < k) onFill[B0(j)] = clue[j] === 1 ? B1(j + 1) : MID(j, 1);
    onEmpty[B1(j)] = B0(j);
  }
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let r = 1; r < len; r++) {
      onFill[MID(j, r)] = r + 1 === len ? B1(j + 1) : MID(j, r + 1);
    }
  }
  accept[B0(k)] = 1;
  accept[B1(k)] = 1;
  return { states: total, start: B0(0), accept, onFill, onEmpty };
}

// ---------------------------------------------------------------------------
// Line deduction: forward/backward reachability over the automaton.
// Scratch buffers are shared by every call (the solver is single threaded and
// deduction never re-enters itself), sized for the largest line and machine.
// ---------------------------------------------------------------------------

const MAX_LINE = 256;
const MAX_STATES = 1024;
const fwdBuf = new Uint8Array((MAX_LINE + 1) * MAX_STATES);
const bwdBuf = new Uint8Array((MAX_LINE + 1) * MAX_STATES);

const CONTRA = 0;
const FINE = 1;

/**
 * Deduce one line. `cells` holds the line's current values (length n);
 * `forced` is filled with the value every consistent completion agrees on
 * (UNKNOWN where completions disagree). Returns CONTRA when no completion
 * of the line matches its clue and the current cells.
 */
function deduceLine(m: LineMachine, cells: Int8Array, n: number, forced: Int8Array): number {
  const S = m.states;
  const onFill = m.onFill;
  const onEmpty = m.onEmpty;
  fwdBuf.fill(0, 0, (n + 1) * S);
  bwdBuf.fill(0, 0, (n + 1) * S);
  fwdBuf[m.start] = 1;
  for (let p = 0; p < n; p++) {
    const cell = cells[p]!;
    const src = p * S;
    const dst = (p + 1) * S;
    let any = 0;
    if (cell !== EMPTY) {
      for (let s = 0; s < S; s++) {
        if (fwdBuf[src + s] === 1) {
          const t = onFill[s]!;
          if (t >= 0) {
            fwdBuf[dst + t] = 1;
            any = 1;
          }
        }
      }
    }
    if (cell !== FILLED) {
      for (let s = 0; s < S; s++) {
        if (fwdBuf[src + s] === 1) {
          const t = onEmpty[s]!;
          if (t >= 0) {
            fwdBuf[dst + t] = 1;
            any = 1;
          }
        }
      }
    }
    if (any === 0) return CONTRA;
  }
  let accepted = 0;
  for (let s = 0; s < S; s++) {
    if (fwdBuf[n * S + s] === 1 && m.accept[s] === 1) {
      bwdBuf[n * S + s] = 1;
      accepted = 1;
    }
  }
  if (accepted === 0) return CONTRA;
  for (let p = n - 1; p >= 0; p--) {
    const cell = cells[p]!;
    const cur = p * S;
    const nxt = (p + 1) * S;
    if (cell !== FILLED) {
      for (let s = 0; s < S; s++) {
        const t = onEmpty[s]!;
        if (t >= 0 && bwdBuf[nxt + t] === 1) bwdBuf[cur + s] = 1;
      }
    }
    if (cell !== EMPTY) {
      for (let s = 0; s < S; s++) {
        const t = onFill[s]!;
        if (t >= 0 && bwdBuf[nxt + t] === 1) bwdBuf[cur + s] = 1;
      }
    }
  }
  if (bwdBuf[m.start] !== 1) return CONTRA;
  for (let p = 0; p < n; p++) {
    if (cells[p] !== UNKNOWN) {
      forced[p] = cells[p]!;
      continue;
    }
    const cur = p * S;
    const nxt = (p + 1) * S;
    let canFill = 0;
    let canEmpty = 0;
    for (let s = 0; s < S; s++) {
      if (fwdBuf[cur + s] !== 1) continue;
      const tf = onFill[s]!;
      if (tf >= 0 && bwdBuf[nxt + tf] === 1) canFill = 1;
      const te = onEmpty[s]!;
      if (te >= 0 && bwdBuf[nxt + te] === 1) canEmpty = 1;
      if (canFill === 1 && canEmpty === 1) break;
    }
    if (canFill === 0 && canEmpty === 0) return CONTRA;
    forced[p] = canFill === 1 ? (canEmpty === 1 ? UNKNOWN : FILLED) : EMPTY;
  }
  return FINE;
}

// ---------------------------------------------------------------------------
// Puzzle solver: propagation over a line worklist, then depth-first search.
// Lines are numbered 0..height-1 for rows and height..height+width-1 for
// columns. Work is metered in line cells examined by deduction; the budget
// is shared by the whole puzzle and checked deterministically.
// ---------------------------------------------------------------------------

interface Solver {
  puzzle: Puzzle;
  rowMachines: LineMachine[];
  colMachines: LineMachine[];
  work: number;
  workBudget: number;
  best: Int8Array;
  bestUnknowns: number;
}

function makeSolver(puzzle: Puzzle, workBudget: number): Solver {
  return {
    puzzle,
    rowMachines: puzzle.rowClues.map(buildMachine),
    colMachines: puzzle.colClues.map(buildMachine),
    work: 0,
    workBudget,
    best: new Int8Array(puzzle.width * puzzle.height),
    bestUnknowns: puzzle.width * puzzle.height + 1,
  };
}

const lineCells = new Int8Array(MAX_LINE);
const lineForced = new Int8Array(MAX_LINE);

/**
 * Propagate `grid` from the given seed lines to a fixed point.
 * Returns false on contradiction. Counts unknowns left when `count` is set.
 */
function propagate(sv: Solver, grid: Int8Array, seeds: number[]): boolean {
  const { width, height } = sv.puzzle;
  const totalLines = height + width;
  const inQueue = new Uint8Array(totalLines);
  const queue: number[] = [];
  for (const ln of seeds) {
    if (inQueue[ln] === 0) {
      inQueue[ln] = 1;
      queue.push(ln);
    }
  }
  while (queue.length > 0) {
    const ln = queue.pop()!;
    inQueue[ln] = 0;
    const isRow = ln < height;
    const idx = isRow ? ln : ln - height;
    const n = isRow ? width : height;
    const machine = isRow ? sv.rowMachines[idx]! : sv.colMachines[idx]!;
    if (isRow) {
      const base = idx * width;
      for (let i = 0; i < n; i++) lineCells[i] = grid[base + i]!;
    } else {
      for (let i = 0; i < n; i++) lineCells[i] = grid[i * width + idx]!;
    }
    sv.work += n * machine.states;
    if (sv.work > sv.workBudget) return false;
    if (deduceLine(machine, lineCells, n, lineForced) === CONTRA) return false;
    for (let i = 0; i < n; i++) {
      const v = lineForced[i]!;
      if (v !== UNKNOWN && lineCells[i] === UNKNOWN) {
        let cellIndex: number;
        let cross: number;
        if (isRow) {
          cellIndex = idx * width + i;
          cross = height + i;
        } else {
          cellIndex = i * width + idx;
          cross = i;
        }
        grid[cellIndex] = v;
        if (inQueue[cross] === 0) {
          inQueue[cross] = 1;
          queue.push(cross);
        }
      }
    }
  }
  return true;
}

function countUnknowns(grid: Int8Array): number {
  let c = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) c++;
  return c;
}

/** Pick the branch cell: an unknown cell of the line with fewest unknowns. */
function pickBranchCell(sv: Solver, grid: Int8Array): number {
  const { width, height } = sv.puzzle;
  const rowUnknown = new Int32Array(height);
  const colUnknown = new Int32Array(width);
  for (let y = 0; y < height; y++) {
    const base = y * width;
    for (let x = 0; x < width; x++) {
      if (grid[base + x] === UNKNOWN) {
        rowUnknown[y]!++;
        colUnknown[x]!++;
      }
    }
  }
  let bestLine = -1;
  let bestCount = Infinity;
  for (let y = 0; y < height; y++) {
    const c = rowUnknown[y]!;
    if (c > 0 && c < bestCount) {
      bestCount = c;
      bestLine = y;
    }
  }
  for (let x = 0; x < width; x++) {
    const c = colUnknown[x]!;
    if (c > 0 && c < bestCount) {
      bestCount = c;
      bestLine = height + x;
    }
  }
  if (bestLine < 0) return -1;
  let cell = -1;
  let cellCross = Infinity;
  if (bestLine < height) {
    const y = bestLine;
    for (let x = 0; x < width; x++) {
      if (grid[y * width + x] === UNKNOWN && colUnknown[x]! < cellCross) {
        cellCross = colUnknown[x]!;
        cell = y * width + x;
      }
    }
  } else {
    const x = bestLine - height;
    for (let y = 0; y < height; y++) {
      if (grid[y * width + x] === UNKNOWN && rowUnknown[y]! < cellCross) {
        cellCross = rowUnknown[y]!;
        cell = y * width + x;
      }
    }
  }
  return cell;
}

function search(sv: Solver, grid: Int8Array): Int8Array | null {
  const unknowns = countUnknowns(grid);
  if (unknowns < sv.bestUnknowns) {
    sv.bestUnknowns = unknowns;
    sv.best.set(grid);
  }
  if (unknowns === 0) return grid;
  if (sv.work > sv.workBudget) return null;
  const cell = pickBranchCell(sv, grid);
  if (cell < 0) return grid;
  const { width, height } = sv.puzzle;
  const y = Math.floor(cell / width);
  const x = cell - y * width;
  for (const value of [FILLED, EMPTY]) {
    const child = grid.slice();
    child[cell] = value;
    if (propagate(sv, child, [y, height + x])) {
      const solved = search(sv, child);
      if (solved !== null) return solved;
    }
    if (sv.work > sv.workBudget) return null;
  }
  return null;
}

function solvePuzzle(puzzle: Puzzle, workBudget: number): Int8Array {
  const sv = makeSolver(puzzle, workBudget);
  const grid = new Int8Array(puzzle.width * puzzle.height);
  const allLines: number[] = [];
  for (let ln = 0; ln < puzzle.height + puzzle.width; ln++) allLines.push(ln);
  if (!propagate(sv, grid, allLines)) return grid;
  const solved = search(sv, grid);
  if (solved !== null) return solved;
  return sv.best;
}

function gridText(puzzle: Puzzle, grid: Int8Array): string {
  const rows: string[] = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    const base = y * puzzle.width;
    for (let x = 0; x < puzzle.width; x++) row += grid[base + x] === FILLED ? '#' : '.';
    rows.push(row);
  }
  return rows.join('\n') + '\n';
}

// ---------------------------------------------------------------------------
// Entry point: answer every instance in the input directory.
// The work budget is per puzzle, in deterministic units, sized so the whole
// set of ten finishes far inside the shared wall budget on one CPU.
// ---------------------------------------------------------------------------

const WORK_PER_PUZZLE = 90_000_000;

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  for (const id of readdirSync(inputDir).sort()) {
    let text: string;
    try {
      text = readPuzzleText(inputDir, id);
    } catch {
      continue;
    }
    const puzzle = readPuzzle(text);
    let grid: Int8Array;
    try {
      grid = solvePuzzle(puzzle, WORK_PER_PUZZLE);
    } catch {
      grid = new Int8Array(puzzle.width * puzzle.height);
    }
    mkdirSync(join(outputDir, id), { recursive: true });
    writeFileSync(join(outputDir, id, 'solution.txt'), gridText(puzzle, grid));
  }
}

function readPuzzleText(inputDir: string, id: string): string {
  return readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8');
}

main();
