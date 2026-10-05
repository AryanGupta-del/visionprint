const BASE = "/api";

async function handle(res) {
  if (!res.ok) {
    let msg = res.statusText;
    try { msg = (await res.json()).detail || msg; } catch { /* not json */ }
    throw new Error(msg);
  }
  return res.json();
}

export const compareImages = (a, b, method) => {
  const fd = new FormData();
  fd.append("image1", a);
  fd.append("image2", b);
  return fetch(`${BASE}/compare?method=${method}`, { method: "POST", body: fd }).then(handle);
};

export const getHistory = () => fetch(`${BASE}/history`).then(handle);

export const getLibrary = () => fetch(`${BASE}/library`).then(handle);

export const addToLibrary = (files) => {
  const fd = new FormData();
  [...files].forEach((f) => fd.append("images", f));
  return fetch(`${BASE}/library/add`, { method: "POST", body: fd }).then(handle);
};

export const clearLibrary = () => fetch(`${BASE}/library`, { method: "DELETE" }).then(handle);

export const searchLibrary = (file, k = 6) => {
  const fd = new FormData();
  fd.append("image", file);
  return fetch(`${BASE}/search?k=${k}`, { method: "POST", body: fd }).then(handle);
};

export const thumbUrl = (id) => `${BASE}/library/thumb/${id}`;