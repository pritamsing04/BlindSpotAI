# BlindSpot AI · Phase 11 test report

**Build** 5760e2047cef48868a661010376764df · Python 3.12.16 · macOS arm64 · Chrome 159 guest session

| Check | Result |
|---|---|
| Before edits | 76 tests passed, zero failures |
| Phase 11 unit tests | 6 passed, zero failures |
| Full suite | 82 passed, zero failures |
| Reference renderer | Original HTML matched byte for byte |
| Offline rebuild | Rebuilt dashboard matched byte for byte |
| Browser widths | 375 and 1440 CSS pixels, 24 views at each width |
| Reference totals and SVG endpoints | 9 of 9 comparisons at each width |
| Filtered CSV | 216 rows per width matched the original CSVs, 432 checks total |
| Empty bundle, different catches at equal totals, fresh load | Passed at both widths |
| Horizontal overflow | None across the 48 width and view combinations, including expanded tables |
| Resource Timing | Zero dashboard subresources recorded. No external URLs or CDNs. Network connections blocked by the page policy |
| Keyboard | Focus checks at both widths. Native Chrome Tab traversal, budget selection, export activation and standalone reload exercised |
| Economics and unavailable memo | Verified experimental scenario selection and unavailable state |
| Native file save | Chrome showed the expected CSV filename but Save was disabled in the target folder. Disk persistence unverified |

The automated local browser page places the generated dashboard in a same-origin inline frame, loads source CSV expectations independently, triggers export and parses the generated Blob before OS saving. It compares every hourly reference value and both plotted endpoints. Browser resource timing measures page requests, not unrelated browser processes. Native checks used the local file directly. A first test raced the browser's page-show reset. The runner now waits for the next animation frame before interacting and the complete rerun passed.

Headless Playwright launches of Chrome and Brave aborted during macOS registration with SIGABRT. The workspace policy rejected an elevated launch. The installed Chrome guest window successfully ran the local browser test instead. No physical phone or dedicated screen-reader session was tested.
