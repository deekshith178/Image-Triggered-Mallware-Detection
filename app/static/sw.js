/* StegoShield Service Worker - PWA & Web Share Target Handler */
const CACHE_NAME = 'stegoshield-shell-v39';
const SHARED_CACHE = 'stegoshield-shared-v1';

const PRECACHE_ASSETS = [

  '/static/dashboard.css?v=39',
  '/static/studio.css?v=39',
  '/static/workflows.css?v=39',
  '/static/dialogs.css?v=39',
  '/static/analysis-view.js?v=39',
  '/static/workspace.js?v=39',
  '/static/personal.js?v=39',
  '/static/dashboard.js?v=39',
  '/static/manifest.webmanifest',
  '/static/icons/icon.svg',
  '/static/icons/icon-192.png',
  '/static/icons/icon-512.png',
  '/static/icons/icon-maskable.png',
  '/static/icons/favicon.ico'
];

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => {
      // cache: 'reload' bypasses the HTTP cache, so a new shell version never precaches a
      // stale dashboard.js/css left over from the previous version.
      return cache.addAll(PRECACHE_ASSETS.map((url) => new Request(url, { cache: 'reload' }))).catch((err) => {
        console.warn('Precache partial warning:', err);
      });
    }).then(() => self.skipWaiting())
  );
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches.keys().then((keys) => {
      return Promise.all(
        keys.map((key) => {
          if (key.startsWith("stegoshield-shell-") && key !== CACHE_NAME) {
            return caches.delete(key);
          }
        })
      );
    }).then(() => self.clients.claim())
  );
});

self.addEventListener('fetch', (event) => {
  const url = new URL(event.request.url);

  // 1. Web Share Target Interception: mobile native share sheet post
  if (event.request.method === 'POST' && url.origin === self.location.origin && url.pathname === '/share-target') {
    event.respondWith((async () => {
      const home = new URL("/", self.location.origin);
      home.searchParams.set("shared", "invalid");
      try {
        const formData = await event.request.formData();
        const files = formData.getAll("file");
        const file = files[0];
        if (files.length === 1 && file instanceof File && file.size > 0 &&
            file.size <= 20 * 1024 * 1024 && /[.](png|jpe?g|bmp)$/i.test(file.name)) {
          const key = crypto.randomUUID();
          const cache = await caches.open(SHARED_CACHE);
          await cache.put("/shared-image/" + key, new Response(file, {
            headers: {
              "Content-Type": file.type || "application/octet-stream",
              "X-File-Name": encodeURIComponent(file.name),
              "X-Shared-At": String(Date.now())
            }
          }));
          home.searchParams.set("shared", key);
        }
      } catch {
        // The landing page explains how to choose a file manually.
      }
      return Response.redirect(home.href, 303);
    })());
    return;
  }

  // 2. Bypass API detection, explanation and report requests (always live network; reports
  //    carry analysis results and must never be cached by the service worker)
  if (url.pathname.startsWith('/analyze') ||
      url.pathname.startsWith('/analyse') ||
      url.pathname.startsWith('/health') ||
      url.pathname.startsWith('/ready') ||
      url.pathname.startsWith('/explain') ||
      url.pathname.startsWith('/localize') ||
      url.pathname.startsWith('/report')) {
    return;
  }

  // Never cache authenticated pages, API data or documentation.
  if (event.request.method !== 'GET' || url.origin !== self.location.origin ||
      !url.pathname.startsWith('/static/') || url.pathname === '/static/index.html') return;

  // 3. Stale-while-revalidate for public static assets
  event.respondWith(
    caches.match(event.request).then((cachedResponse) => {
      const fetchPromise = fetch(event.request).then((networkResponse) => {
        if (networkResponse && networkResponse.status === 200 && event.request.method === 'GET') {
          const responseToCache = networkResponse.clone();
          caches.open(CACHE_NAME).then((cache) => {
            cache.put(event.request, responseToCache);
          });
        }
        return networkResponse;
      }).catch(() => cachedResponse);

      return cachedResponse || fetchPromise;
    })
  );
});
