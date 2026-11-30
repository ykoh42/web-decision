import type {RemoteTarget} from './gemma-v1-e4b-remote-evidence.mjs';

/** Executed in the browser: reject ignored ranges before reading and bound decoded body bytes. */
export async function fetchE4BBounded(input: RemoteTarget) {
  if (!Number.isSafeInteger(input.bytes) || input.bytes < 1) throw new Error('Invalid expected response size.');
  const headers = input.range
    ? {Range: `bytes=${input.range.offset}-${input.range.offset + input.bytes - 1}`}
    : undefined;
  const response = await fetch(input.url, {...(headers ? {headers} : {}), cache: 'no-store', credentials: 'omit'});
  const contentRange = response.headers.get('content-range');
  const contentLength = response.headers.get('content-length');
  let reader: ReadableStreamDefaultReader<Uint8Array> | undefined;
  try {
    (() => {
      if (response.status !== (input.range ? 206 : 200)) throw new Error(`Unexpected HTTP ${response.status}.`);
      if (input.range) {
        const expected = `bytes ${input.range.offset}-${input.range.offset + input.bytes - 1}/${input.range.total}`;
        if (contentRange !== expected || contentLength !== String(input.bytes))
          throw new Error('Inaccessible or unexpected remote range headers.');
      } else if (contentLength !== null && Number(contentLength) > input.bytes) {
        throw new Error('Remote file declares more than the pinned bytes.');
      }
    })();
    if (!response.body) throw new Error('Remote response has no readable body.');
    reader = response.body.getReader();
    const bytes = await (async () => {
      const buffer = new Uint8Array(input.bytes);
      let offset = 0;
      for (;;) {
        const part = await reader!.read();
        if (part.done) break;
        if (part.value.byteLength > buffer.byteLength - offset)
          throw new Error('Remote response exceeded the pinned bytes.');
        buffer.set(part.value, offset);
        offset += part.value.byteLength;
      }
      if (offset !== input.bytes) throw new Error('Remote response ended before the pinned bytes.');
      return buffer;
    })();
    const hash = await crypto.subtle.digest('SHA-256', bytes);
    return {
      role: input.role,
      requestedUrl: input.url,
      finalHost: new URL(response.url).hostname,
      status: response.status,
      bytes: bytes.byteLength,
      sha256: [...new Uint8Array(hash)].map((value) => value.toString(16).padStart(2, '0')).join(''),
      contentRange,
      contentLength
    };
  } catch (error) {
    if (reader) await reader.cancel().catch(() => {});
    else await response.body?.cancel().catch(() => {});
    throw error;
  } finally {
    reader?.releaseLock();
  }
}
