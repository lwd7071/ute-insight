# Prediction Playground regression tests

From `frontend`, run the data tests with Node.js 24.

```sh
node --test tests/playground-results.test.mjs
```

For browser tests, install the optional runner and Chromium, then build and start the app locally.

```sh
npm install --no-save --package-lock=false playwright-core
npx playwright-core install chromium
npm run build
npm run start -- --hostname 127.0.0.1 --port 4179
```

In a second terminal, run the smoke tests.

```sh
node --test tests/playground-browser.test.mjs
```

Use `PLAYGROUND_TEST_URL` to target another local frontend URL or `PLAYGROUND_TEST_CHROMIUM` to point to an installed Chromium executable. The browser intercepts the V5 API with synthetic fixture responses. The test counts prediction POSTs while switching tabs and checks stale inputs, partial failures, and mobile dark mode without starting the backend or training models.
