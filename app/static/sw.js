/* StegoShield Service Worker - PWA & Web Share Target Handler */
const CACHE_NAME = 'stegoshield-shell-v24';
const SHARED_CACHE = 'stegoshield-shared-v1';

const PRECACHE_ASSETS = [
  '/',
  '/static/dashboard.css?v=24',
  '/static/analysis-view.js?v=24',
  '/static/dashboard.js?v=24',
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
          if (key !== CACHE_NAME && key !== SHARED_CACHE) {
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
  if (event.request.method === 'POST' && url.pathname === '/share-target') {
    event.respondWith((async () => {
      try {
        const formData = await event.request.formData();
        const file = formData.get('file');
        if (file && file.size > 0) {
          const cache = await caches.open(SHARED_CACHE);
          const response = new Response(file, {
            headers: {
              'Content-Type': file.type || 'image/png',
              'X-File-Name': encodeURIComponent(file.name || 'shared_image.png')
            }
          });
          await cache.put('/shared-image', response);
        }
      } catch (err) {
        console.warn('Share target extraction error:', err);
      }
      return Response.redirect('/?shared=true', 303);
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

  // 3. Stale-while-revalidate for static assets & dashboard shell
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
