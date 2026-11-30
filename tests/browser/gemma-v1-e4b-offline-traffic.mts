/** Classify external requests and package model-asset reads after offline mode starts. */
export function forbiddenOfflineRequest(requestUrl: string, origin: string): string | undefined {
  const url = new URL(requestUrl);
  if (!['http:', 'https:'].includes(url.protocol)) return undefined;
  if (url.origin !== origin || url.pathname.includes('/gemma4-v1-e4b/')) return url.origin + url.pathname;
  return undefined;
}
