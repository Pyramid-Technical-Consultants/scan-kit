/** True when a call into the plot wasm trapped.
 *
 * The plot wasm builds with panic=abort, so any Rust panic or heap-corruption
 * assertion ends the call in a hard trap. wasm-bindgen's borrow flag never
 * releases after that, which bricks the instance permanently: every later
 * call throws the "recursive use" aliasing error. The heap itself is shared
 * module-wide, so the only honest recovery is abandoning the instance and
 * letting the next view open build a fresh one — a recreated instance still
 * allocates from the same suspect heap.
 */
export function isPlotFatal(reason: unknown): boolean {
  const text = (reason instanceof Error ? reason.message : String(reason)).toLowerCase();
  return (
    text.includes("recursive use of an object") ||
    text.includes("unreachable code should not be executed") ||
    text.includes("unreachable executed") ||
    text.includes("memory access out of bounds") ||
    text.includes("out of bounds memory access")
  );
}

export const PLOT_FATAL_NOTICE =
  "The plot renderer crashed — close and reopen this view to redraw it.";
