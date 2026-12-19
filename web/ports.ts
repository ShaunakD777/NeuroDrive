// The ports of the browser tests' own servers (limitation L5.5, ADR-116), read from the two
// variables ND_E2E_API_PORT (the Python server) and ND_E2E_WEB_PORT (the page). Used by
// playwright.config.ts, which starts both servers, and by vite.config.ts, which serves the page.

/** The port in the environment variable `name`, or `fallback` when it is unset or empty. */
export function portFrom(name: "ND_E2E_API_PORT" | "ND_E2E_WEB_PORT", fallback: number): number {
  const text = process.env[name];
  if (text === undefined || text === "") return fallback;
  const port = Number(text);
  if (!Number.isInteger(port) || port < 1 || port > 65_535) {
    throw new Error(`${name} must be a port number from 1 to 65535, not "${text}"`);
  }
  return port;
}
