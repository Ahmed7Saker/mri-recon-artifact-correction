// Requests to the viewer's server. Errors arrive as {error: message} and are thrown.

async function unpack(response) {
  const data = await response.json();
  if (data.error) throw new Error(data.error);
  return data;
}

export const getJSON = async url => unpack(await fetch(url));

export const postJSON = async (url, body = {}) => unpack(await fetch(url, {
  method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
}));

const scans = new Map();

/** One scan with its images and movie. Scans are kept, so asking again for the same settings is instant. */
export function getScan(settings, refresh = false) {
  const key = JSON.stringify(settings);
  if (refresh || !scans.has(key)) {
    const scan = postJSON('/api/scan', { ...settings, refresh });
    scan.catch(() => scans.delete(key));
    scans.set(key, scan);
  }
  return scans.get(key);
}
