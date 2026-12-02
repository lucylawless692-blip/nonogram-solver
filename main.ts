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
//   4. When propagation stalls with cells still unknown, the solver searches.
//      It counts the consistent completions of the tightest lines through the
//      same automata and branches on the line with the fewest completions:
//      each completion is applied whole and propagated, backtracking on
//      contradiction. When a line still has too many completions it branches
//      on a single cell of that line, majority value first. The puzzles are
//      guaranteed solvable, so the search always has a target.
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
 * Forward and backward reachability for one line: after the call, fwdBuf
 * holds, per position p, the states reachable after consuming cells [0, p)
 * consistently, and bwdBuf the states from which cells [p, n) can still be
 * completed to an accepting state. Returns false when the line has no
 * consistent completion at all.
 */
function computeReach(m: LineMachine, cells: Int8Array, n: number): boolean {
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
    if (any === 0) return false;
  }
  let accepted = 0;
  for (let s = 0; s < S; s++) {
    if (fwdBuf[n * S + s] === 1 && m.accept[s] === 1) {
      bwdBuf[n * S + s] = 1;
      accepted = 1;
    }
  }
  if (accepted === 0) return false;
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
  return bwdBuf[m.start] === 1;
}

/**
 * Deduce one line. `cells` holds the line's current values (length n);
 * `forced` is filled with the value every consistent completion agrees on
 * (UNKNOWN where completions disagree). Returns CONTRA when no completion
 * of the line matches its clue and the current cells.
 */
function deduceLine(m: LineMachine, cells: Int8Array, n: number, forced: Int8Array): number {
  if (!computeReach(m, cells, n)) return CONTRA;
  const S = m.states;
  const onFill = m.onFill;
  const onEmpty = m.onEmpty;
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
// Counting and enumerating a line's consistent completions, through the same
// automaton. The search branches on whole lines when few completions remain:
// fixing an entire line at once prunes far harder than fixing single cells.
// ---------------------------------------------------------------------------

const cntBuf = new Float64Array((MAX_LINE + 1) * MAX_STATES);

/** How many completions of the line match its clue and cells, capped. */
function countCompletions(m: LineMachine, cells: Int8Array, n: number, cap: number): number {
  const S = m.states;
  cntBuf.fill(0, 0, (n + 1) * S);
  cntBuf[m.start] = 1;
  for (let p = 0; p < n; p++) {
    const cell = cells[p]!;
    const src = p * S;
    const dst = (p + 1) * S;
    if (cell !== EMPTY) {
      for (let s = 0; s < S; s++) {
        const c = cntBuf[src + s]!;
        if (c > 0) {
          const t = m.onFill[s]!;
          if (t >= 0) cntBuf[dst + t] = Math.min(cap, cntBuf[dst + t]! + c);
        }
      }
    }
    if (cell !== FILLED) {
      for (let s = 0; s < S; s++) {
        const c = cntBuf[src + s]!;
        if (c > 0) {
          const t = m.onEmpty[s]!;
          if (t >= 0) cntBuf[dst + t] = Math.min(cap, cntBuf[dst + t]! + c);
        }
      }
    }
  }
  let total = 0;
  for (let s = 0; s < S; s++) {
    if (m.accept[s] === 1) total = Math.min(cap, total + cntBuf[n * S + s]!);
  }
  return total;
}

/** Up to `limit` completions of the line, each a full FILLED/EMPTY array. */
function enumerateCompletions(m: LineMachine, cells: Int8Array, n: number, limit: number): Int8Array[] {
  const out: Int8Array[] = [];
  if (!computeReach(m, cells, n)) return out;
  const S = m.states;
  const cur = new Int8Array(n);
  const walk = (p: number, s: number): void => {
    if (out.length >= limit) return;
    if (p === n) {
      if (m.accept[s] === 1) out.push(cur.slice());
      return;
    }
    const cell = cells[p]!;
    if (cell !== EMPTY) {
      const t = m.onFill[s]!;
      if (t >= 0 && bwdBuf[(p + 1) * S + t] === 1) {
        cur[p] = FILLED;
        walk(p + 1, t);
      }
    }
    if (out.length >= limit) return;
    if (cell !== FILLED) {
      const t = m.onEmpty[s]!;
      if (t >= 0 && bwdBuf[(p + 1) * S + t] === 1) {
        cur[p] = EMPTY;
        walk(p + 1, t);
      }
    }
  };
  walk(0, m.start);
  return out;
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

const COUNT_CAP = 1_000_000;
const LINE_BRANCH_LIMIT = 192;
const OPEN_PHASE_UNKNOWNS = 10;
const branchCells = new Int8Array(MAX_LINE);

function machineOf(sv: Solver, ln: number): LineMachine {
  return ln < sv.puzzle.height ? sv.rowMachines[ln]! : sv.colMachines[ln - sv.puzzle.height]!;
}

/** Copy line ln's current cells into `out`; returns the line's length. */
function extractLine(sv: Solver, grid: Int8Array, ln: number, out: Int8Array): number {
  const { width, height } = sv.puzzle;
  if (ln < height) {
    const base = ln * width;
    for (let i = 0; i < width; i++) out[i] = grid[base + i]!;
    return width;
  }
  const x = ln - height;
  for (let i = 0; i < height; i++) out[i] = grid[i * width + x]!;
  return height;
}

/** Write a full line assignment (one enumerated completion) into the grid. */
function applyLine(sv: Solver, grid: Int8Array, ln: number, values: Int8Array): void {
  const { width, height } = sv.puzzle;
  if (ln < height) {
    const base = ln * width;
    for (let i = 0; i < width; i++) grid[base + i] = values[i]!;
  } else {
    const x = ln - height;
    for (let i = 0; i < height; i++) grid[i * width + x] = values[i]!;
  }
}

/** The lines crossing line ln: every column for a row, every row for a column. */
function crossingLines(sv: Solver, ln: number): number[] {
  const { width, height } = sv.puzzle;
  const out: number[] = [];
  if (ln < height) {
    for (let x = 0; x < width; x++) out.push(height + x);
  } else {
    for (let y = 0; y < height; y++) out.push(y);
  }
  return out;
}

/**
 * Depth-first search. At each node the tightest open lines (fewest unknown
 * cells) have their consistent completions counted through the automaton;
 * the search branches on the line with the fewest completions, trying each
 * completion in turn when there are few enough, and otherwise branches on a
 * single cell of that line, trying first the value more completions prefer.
 */
function search(sv: Solver, grid: Int8Array): Int8Array | null {
  const unknowns = countUnknowns(grid);
  if (unknowns < sv.bestUnknowns) {
    sv.bestUnknowns = unknowns;
    sv.best.set(grid);
  }
  if (unknowns === 0) return grid;
  if (sv.work > sv.workBudget) return null;
  const { width, height } = sv.puzzle;
  const totalLines = width + height;

  const perLineUnknown = new Int32Array(totalLines);
  const open: { ln: number; openCells: number }[] = [];
  for (let y = 0; y < height; y++) {
    const base = y * width;
    let c = 0;
    for (let x = 0; x < width; x++) if (grid[base + x] === UNKNOWN) c++;
    perLineUnknown[y] = c;
    if (c > 0) open.push({ ln: y, openCells: c });
  }
  for (let x = 0; x < width; x++) {
    let c = 0;
    for (let y = 0; y < height; y++) if (grid[y * width + x] === UNKNOWN) c++;
    perLineUnknown[height + x] = c;
    if (c > 0) open.push({ ln: height + x, openCells: c });
  }
  if (open.length === 0) return grid;
  open.sort((a, b) => a.openCells - b.openCells || a.ln - b.ln);

  if (open[0]!.openCells > OPEN_PHASE_UNKNOWNS) {
    // Wide-open phase: every line still has a huge number of completions, so
    // counting them buys nothing and costs dearly. Branch cheaply instead,
    // on a cell of the tightest line whose crossing line is also tight.
    const ln = open[0]!.ln;
    const n0 = extractLine(sv, grid, ln, branchCells);
    let cellPos = -1;
    let cellCross = Infinity;
    for (let i = 0; i < n0; i++) {
      if (branchCells[i] !== UNKNOWN) continue;
      const crossLn = ln < height ? height + i : i;
      if (perLineUnknown[crossLn]! < cellCross) {
        cellCross = perLineUnknown[crossLn]!;
        cellPos = i;
      }
    }
    if (cellPos < 0) return null;
    const cellIndex = ln < height ? ln * width + cellPos : cellPos * width + (ln - height);
    const seeds = ln < height ? [ln, height + cellPos] : [cellPos, ln];
    for (const value of [FILLED, EMPTY]) {
      const child = grid.slice();
      child[cellIndex] = value;
      if (propagate(sv, child, seeds)) {
        const solved = search(sv, child);
        if (solved !== null) return solved;
      }
      if (sv.work > sv.workBudget) return null;
    }
    return null;
  }

  let branchLine = -1;
  let branchCount = Infinity;
  const probe = Math.min(open.length, 8);
  for (let i = 0; i < probe; i++) {
    const ln = open[i]!.ln;
    const n = extractLine(sv, grid, ln, branchCells);
    const machine = machineOf(sv, ln);
    sv.work += n * machine.states;
    const count = countCompletions(machine, branchCells, n, COUNT_CAP);
    if (count === 0) return null;
    if (count < branchCount) {
      branchCount = count;
      branchLine = ln;
    }
    if (sv.work > sv.workBudget) return null;
  }
  const n = extractLine(sv, grid, branchLine, branchCells);
  const machine = machineOf(sv, branchLine);

  if (branchCount <= LINE_BRANCH_LIMIT) {
    const completions = enumerateCompletions(machine, branchCells, n, LINE_BRANCH_LIMIT);
    sv.work += completions.length * n;
    const seeds = crossingLines(sv, branchLine);
    for (const completion of completions) {
      const child = grid.slice();
      applyLine(sv, child, branchLine, completion);
      if (propagate(sv, child, seeds)) {
        const solved = search(sv, child);
        if (solved !== null) return solved;
      }
      if (sv.work > sv.workBudget) return null;
    }
    return null;
  }

  // Too many completions to branch on the line: branch on one of its cells,
  // the one whose crossing line is tightest, majority value first.
  let cellPos = -1;
  let cellCross = Infinity;
  for (let i = 0; i < n; i++) {
    if (branchCells[i] !== UNKNOWN) continue;
    const crossLn = branchLine < height ? height + i : i;
    if (perLineUnknown[crossLn]! < cellCross) {
      cellCross = perLineUnknown[crossLn]!;
      cellPos = i;
    }
  }
  if (cellPos < 0) return null;
  branchCells[cellPos] = FILLED;
  sv.work += n * machine.states;
  const withFill = countCompletions(machine, branchCells, n, COUNT_CAP);
  branchCells[cellPos] = EMPTY;
  sv.work += n * machine.states;
  const withEmpty = countCompletions(machine, branchCells, n, COUNT_CAP);
  branchCells[cellPos] = UNKNOWN;
  const order = withFill >= withEmpty ? [FILLED, EMPTY] : [EMPTY, FILLED];
  const cellIndex = branchLine < height ? branchLine * width + cellPos : cellPos * width + (branchLine - height);
  const seeds = branchLine < height ? [branchLine, height + cellPos] : [cellPos, branchLine];
  for (const value of order) {
    const child = grid.slice();
    child[cellIndex] = value;
    if (propagate(sv, child, seeds)) {
      const solved = search(sv, child);
      if (solved !== null) return solved;
    }
    if (sv.work > sv.workBudget) return null;
  }
  return null;
}

const ANNEAL_PROPOSALS = 240_000;
const ANNEAL_RESTARTS = 3;
const ANNEAL_WORK_CHARGE = 20_000_000;

function solvePuzzle(puzzle: Puzzle, workBudget: number): { grid: Int8Array; work: number } {
  const sv = makeSolver(puzzle, workBudget);
  const grid = new Int8Array(puzzle.width * puzzle.height);
  const allLines: number[] = [];
  for (let ln = 0; ln < puzzle.height + puzzle.width; ln++) allLines.push(ln);
  if (!propagate(sv, grid, allLines)) return { grid, work: sv.work };
  const solved = search(sv, grid);
  if (solved !== null) return { grid: solved, work: sv.work };
  // Exact search stalled: hand over to the annealing phase. A zero-energy
  // grid satisfies every clue by construction; if annealing falls short,
  // the exact search's best partial grid is the answer instead.
  const annealed = anneal(puzzle, ANNEAL_PROPOSALS, ANNEAL_RESTARTS);
  const work = sv.work + ANNEAL_WORK_CHARGE;
  if (annealed.energy === 0) return { grid: annealed.grid, work };
  return { grid: sv.best, work };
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
// Annealing phase, for the hard near-random puzzles where exact search
// stalls: every row always holds an exact completion of its clue, encoded by
// its blocks' start positions, and the energy of a grid is the total
// run-edit distance of its columns from their clues (zero exactly when the
// grid solves the puzzle). A move shifts one block inside its slack. A
// fixed-seed PRNG and a fixed proposal budget keep the phase deterministic:
// no clock, no Math.random, the same proposals on every run.
// ---------------------------------------------------------------------------

function fnvSeed(puzzle: Puzzle): number {
  let h = 2166136261 >>> 0;
  const mix = (v: number): void => {
    h ^= v & 0xff;
    h = Math.imul(h, 16777619);
    h ^= (v >> 8) & 0xff;
    h = Math.imul(h, 16777619);
    h ^= (v >> 16) & 0xff;
    h = Math.imul(h, 16777619);
    h ^= (v >>> 24) & 0xff;
    h = Math.imul(h, 16777619);
  };
  mix(puzzle.width);
  mix(puzzle.height);
  for (const clue of puzzle.rowClues) {
    mix(clue.length);
    for (const b of clue) mix(b);
  }
  for (const clue of puzzle.colClues) {
    mix(clue.length);
    for (const b of clue) mix(b);
  }
  return h >>> 0;
}

function makeRng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const runsScratch = new Int32Array(MAX_LINE);
const distPrev = new Float64Array(MAX_LINE + 1);
const distCurr = new Float64Array(MAX_LINE + 1);

/** Run lengths of one column of the grid; returns their count. */
function columnRuns(grid: Int8Array, width: number, height: number, x: number, out: Int32Array): number {
  let count = 0;
  let run = 0;
  for (let y = 0; y < height; y++) {
    if (grid[y * width + x] === FILLED) {
      run++;
    } else if (run > 0) {
      out[count++] = run;
      run = 0;
    }
  }
  if (run > 0) out[count++] = run;
  return count;
}

/** Edit distance between run lists: substitution |a-b|, indel = the run's length. */
function runDistance(a: Int32Array, an: number, b: number[]): number {
  const bn = b.length;
  distPrev[0] = 0;
  for (let j = 1; j <= bn; j++) distPrev[j] = distPrev[j - 1]! + b[j - 1]!;
  for (let i = 1; i <= an; i++) {
    distCurr[0] = distPrev[0]! + a[i - 1]!;
    for (let j = 1; j <= bn; j++) {
      const sub = distPrev[j - 1]! + Math.abs(a[i - 1]! - b[j - 1]!);
      const del = distPrev[j]! + a[i - 1]!;
      const ins = distCurr[j - 1]! + b[j - 1]!;
      distCurr[j] = Math.min(sub, del, ins);
    }
    for (let j = 0; j <= bn; j++) distPrev[j] = distCurr[j]!;
  }
  return distPrev[bn]!;
}

interface AnnealResult {
  grid: Int8Array;
  energy: number;
}

function anneal(puzzle: Puzzle, proposals: number, restarts: number): AnnealResult {
  const { width, height } = puzzle;
  const grid = new Int8Array(width * height);
  const starts: Int32Array[] = puzzle.rowClues.map((clue) => new Int32Array(clue.length));
  const movable: number[] = [];
  for (let y = 0; y < height; y++) if (puzzle.rowClues[y]!.length > 0) movable.push(y);
  const colEnergy = new Float64Array(width);
  const baseSeed = fnvSeed(puzzle);
  let bestGrid = grid.slice();
  let bestEnergy = Infinity;
  const perRestart = Math.max(1, Math.floor(proposals / restarts));
  const affected: number[] = [];
  const pendingEnergy = new Float64Array(width);

  for (let restart = 0; restart < restarts; restart++) {
    const rng = makeRng((baseSeed + Math.imul(restart + 1, 0x9e3779b9)) >>> 0);
    // Lay out every row as a random valid completion of its clue.
    grid.fill(EMPTY);
    for (let y = 0; y < height; y++) {
      const clue = puzzle.rowClues[y]!;
      const st = starts[y]!;
      let minStart = 0;
      for (let j = 0; j < clue.length; j++) {
        let rest = 0;
        for (let t = j; t < clue.length; t++) rest += clue[t]! + 1;
        rest -= 1;
        const maxStart = width - rest;
        const s = minStart + Math.floor(rng() * (maxStart - minStart + 1));
        st[j] = s;
        for (let i = 0; i < clue[j]!; i++) grid[y * width + s + i] = FILLED;
        minStart = s + clue[j]! + 1;
      }
    }
    let total = 0;
    for (let x = 0; x < width; x++) {
      const rn = columnRuns(grid, width, height, x, runsScratch);
      colEnergy[x] = runDistance(runsScratch, rn, puzzle.colClues[x]!);
      total += colEnergy[x]!;
    }
    if (total < bestEnergy) {
      bestEnergy = total;
      bestGrid = grid.slice();
    }
    if (total === 0) break;

    const t0 = 2.5;
    const tEnd = 0.08;
    for (let step = 0; step < perRestart && total > 0; step++) {
      const temp = t0 * Math.pow(tEnd / t0, step / perRestart);
      const y = movable[Math.floor(rng() * movable.length)]!;
      const clue = puzzle.rowClues[y]!;
      const st = starts[y]!;
      const j = Math.floor(rng() * clue.length);
      const len = clue[j]!;
      const lo = j === 0 ? 0 : st[j - 1]! + clue[j - 1]! + 1;
      const hi = j === clue.length - 1 ? width - len : st[j + 1]! - len - 1;
      if (hi <= lo) continue;
      const s = st[j]!;
      let s2: number;
      if (rng() < 0.75) {
        const shift = (rng() < 0.5 ? -1 : 1) * (1 + Math.floor(rng() * 2));
        s2 = Math.min(hi, Math.max(lo, s + shift));
      } else {
        s2 = lo + Math.floor(rng() * (hi - lo + 1));
      }
      if (s2 === s) continue;
      // Columns touched: the block's old and new spans.
      affected.length = 0;
      const from = Math.min(s, s2);
      const to = Math.max(s + len, s2 + len);
      for (let x = from; x < to; x++) affected.push(x);
      let oldSum = 0;
      for (const x of affected) oldSum += colEnergy[x]!;
      const base = y * width;
      for (let i = 0; i < len; i++) grid[base + s + i] = EMPTY;
      for (let i = 0; i < len; i++) grid[base + s2 + i] = FILLED;
      let newSum = 0;
      for (const x of affected) {
        const rn = columnRuns(grid, width, height, x, runsScratch);
        pendingEnergy[x] = runDistance(runsScratch, rn, puzzle.colClues[x]!);
        newSum += pendingEnergy[x]!;
      }
      const delta = newSum - oldSum;
      if (delta <= 0 || rng() < Math.exp(-delta / temp)) {
        for (const x of affected) colEnergy[x] = pendingEnergy[x]!;
        st[j] = s2;
        total += delta;
        if (total < bestEnergy) {
          bestEnergy = total;
          bestGrid = grid.slice();
          if (total === 0) break;
        }
      } else {
        for (let i = 0; i < len; i++) grid[base + s2 + i] = EMPTY;
        for (let i = 0; i < len; i++) grid[base + s + i] = FILLED;
      }
    }
    if (bestEnergy === 0) break;
  }
  return { grid: bestGrid, energy: bestEnergy };
}

// ---------------------------------------------------------------------------
// Entry point: answer every instance in the input directory.
// One deterministic work pool is shared by the whole set: easy puzzles use
// little of it and leave the rest to the hard ones, while a per-puzzle floor
// guarantees every instance a real attempt. The pool is sized so the set
// finishes far inside the shared wall budget on one CPU.
// ---------------------------------------------------------------------------

const TOTAL_WORK = 320_000_000;
const EXACT_WORK_CAP = 45_000_000;
const MIN_WORK_PER_PUZZLE = 3_000_000;

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(inputDir).sort();
  let pool = TOTAL_WORK;
  for (let idx = 0; idx < ids.length; idx++) {
    const id = ids[idx]!;
    let text: string;
    try {
      text = readPuzzleText(inputDir, id);
    } catch {
      continue;
    }
    const puzzle = readPuzzle(text);
    const left = ids.length - idx;
    const budget = Math.min(EXACT_WORK_CAP, Math.max(MIN_WORK_PER_PUZZLE, pool - (left - 1) * MIN_WORK_PER_PUZZLE));
    let grid: Int8Array;
    try {
      const result = solvePuzzle(puzzle, budget);
      grid = result.grid;
      pool -= Math.min(result.work, budget);
      if (pool < 0) pool = 0;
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
