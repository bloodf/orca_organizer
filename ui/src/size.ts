/** Megabytes for the saved-copies line: one decimal, and never 0 for a file that has bytes. */
export const megabytes = (bytes: number): number => (bytes > 0 ? Math.max(0.1, Math.round(bytes / 1e5) / 10) : 0);
