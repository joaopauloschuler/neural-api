# Vendored files

The client loads these files from disk. It makes no network request at run time.

| File | Library | Version | Source URL | sha256 | Licence |
| --- | --- | --- | --- | --- | --- |
| `bootstrap-5.3.9/css/bootstrap.min.css` | Bootstrap | 5.3.9 | https://cdn.jsdelivr.net/npm/bootstrap@5.3.9/dist/css/bootstrap.min.css | `9caac977a0af0c2229abd397eee3345899c4020da2a1a0b711c1cc543fe3719d` | MIT |
| `bootstrap-5.3.9/js/bootstrap.bundle.min.js` | Bootstrap (bundle includes Popper 2) | 5.3.9 | https://cdn.jsdelivr.net/npm/bootstrap@5.3.9/dist/js/bootstrap.bundle.min.js | `4ad2ad30a7df1fa0a615c4cfeb1aeffbe92019a8dff0262c99464acbd56dca5c` | MIT |
| `bootstrap-5.3.9/LICENSE` | Bootstrap | 5.3.9 | https://cdn.jsdelivr.net/npm/bootstrap@5.3.9/LICENSE | `bc0cd18d94c028f1c0b62ec9fdaddcb9921c1e07c29cf52dc7df8cca9daf2488` | MIT |
| `marked-18.4.1/marked.umd.js` | marked (Markdown to HTML, UMD build: `window.marked`) | 18.4.1 | https://cdn.jsdelivr.net/npm/marked@18.4.1/lib/marked.umd.js | `37cbf86d5a315ddec5bfdbe48e4faa381d58f15bd1fc8d2b304d7dd72adff6bb` | MIT |
| `marked-18.4.1/LICENSE` | marked | 18.4.1 | https://cdn.jsdelivr.net/npm/marked@18.4.1/LICENSE | `8e3a3f82f59a60958f56ca08f445647c32a4733dc7ca6c2c46f6eb898471ab9c` | MIT |
| `dompurify-3.5.1/purify.min.js` | DOMPurify (HTML sanitizer: `window.DOMPurify`) | 3.5.1 | https://cdn.jsdelivr.net/npm/dompurify@3.5.1/dist/purify.min.js | `a13be6d8a4a810f42894a3112b219d642e403146100afee22d923a0ae9476d64` | MPL-2.0 OR Apache-2.0 |
| `dompurify-3.5.1/LICENSE` | DOMPurify | 3.5.1 | https://cdn.jsdelivr.net/npm/dompurify@3.5.1/LICENSE | `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30` | MPL-2.0 OR Apache-2.0 |
| `highlightjs-11.12.0/highlight.min.js` | highlight.js, common languages build (`window.hljs`) | 11.12.0 | https://cdn.jsdelivr.net/npm/@highlightjs/cdn-assets@11.12.0/highlight.min.js | `8ab71eb09c51f501e5e25157d9cff100e46cc29bcbfc744d0b746d451fca7f53` | BSD-3-Clause |
| `highlightjs-11.12.0/languages/delphi.min.js` | highlight.js Delphi / Pascal language (aliases `pascal`, `pas`, `lpr`, `freepascal`, `lazarus`; not in the common build) | 11.12.0 | https://cdn.jsdelivr.net/npm/@highlightjs/cdn-assets@11.12.0/languages/delphi.min.js | `a382676df421565798d45fe760da0e6112bc5288cac0f8ade716bba63cf70bb0` | BSD-3-Clause |
| `highlightjs-11.12.0/LICENSE` | highlight.js | 11.12.0 | https://cdn.jsdelivr.net/npm/@highlightjs/cdn-assets@11.12.0/LICENSE | `6c081431591d9df696c82dc598fe1423765b8a299b200ed00b281afd0f64c490` | BSD-3-Clause |
| `katex-0.19.2/katex.min.js` | KaTeX (LaTeX formulas to MathML: `window.katex`; its CSS and fonts serve only its HTML output, which the client does not use) | 0.19.2 | https://cdn.jsdelivr.net/npm/katex@0.19.2/dist/katex.min.js | `62d7d9928cba5980233b031e2c540b44ee31d2dc98bd85541773ea9bf7c55554` | MIT |
| `katex-0.19.2/LICENSE` | KaTeX | 0.19.2 | https://cdn.jsdelivr.net/npm/katex@0.19.2/LICENSE | `766ccc1f306c885aa45542a9846bbd0a505b27a0374f146778171c2254ce18e3` | MIT |

Downloaded on 2026-12-13, KaTeX on 2026-12-26. `bootstrap.min.css`, `bootstrap.bundle.min.js`, `marked.umd.js` and `purify.min.js` end with a `sourceMappingURL` comment; the `.map` files are not vendored, so browser developer tools report a missing source map. Nothing else depends on them. The colours of highlighted code are in `css/webui.css` (`.hljs-*`), not a vendored theme, so they follow the light and dark mode.

