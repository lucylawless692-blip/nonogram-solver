# Nonogram Solver

An original nonogram (paint-by-numbers) solver written in TypeScript for
Node 22, with no dependencies beyond Node's built-in modules.

## How it solves

1. **Line automata.** Every row and column clue is compiled into a small
   finite automaton whose states track how much of the clue has been matched
   so far: between blocks, inside a block, or in the forced gap after one.
2. **Exact line deduction.** A forward and a backward reachability pass of
   the automaton over a line's current cells finds every cell that all
   consistent completions agree on. If no accepting path survives, the line
   contradicts. This squeezes each clue for everything it implies on its own.
3. **Propagation.** Deduction runs over a worklist of lines to a fixed point;
   every newly forced cell enqueues the line crossing it.
4. **Search.** When propagation stalls, the solver branches — on a cell of
   the most constrained line first, and, in the strengthened search, on whole
   line completions counted and enumerated through the same automata —
   propagating after every guess and backtracking on contradiction.

## Determinism

The program reads no clock and uses no randomness. Search effort is metered
in deterministic work units (line cells examined by deduction), never in
wall time, so repeated runs on the same input produce byte-identical output.
If a puzzle ever exhausted its work budget, the best partial grid seen
(fewest unknown cells) is answered, with unknown cells written empty.

## Running

The program answers every instance directory found in the input directory:

```sh
MAKEFUN_INPUT_DIR=<input> MAKEFUN_OUTPUT_DIR=<output> node main.ts
```

It reads `<input>/<id>/puzzle.txt` and writes `<output>/<id>/solution.txt`,
one row per line, `#` for a filled cell and `.` for an empty one.
