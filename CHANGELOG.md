## [0.11.1](https://github.com/ai-nd-co/agent-tools/compare/py-v0.11.0...py-v0.11.1) (2026-12-29)

### Bug Fixes

* **tts:** the qwen voice's share of the card stays fixed ([#35](https://github.com/ai-nd-co/agent-tools/issues/35)) ([8f3ada7](https://github.com/ai-nd-co/agent-tools/commit/8f3ada7c155278bc8acdfc6cd917d8973ed14bbd))

## [0.11.0](https://github.com/ai-nd-co/agent-tools/compare/py-v0.10.1...py-v0.11.0) (2026-12-29)

### Features

* **tts:** the Qwen3-TTS voice, on the speech cluster only ([#34](https://github.com/ai-nd-co/agent-tools/issues/34)) ([5432c3e](https://github.com/ai-nd-co/agent-tools/commit/5432c3ee05ef39991896936eb4f7c4d5944847ae))

## [0.10.1](https://github.com/ai-nd-co/agent-tools/compare/py-v0.10.0...py-v0.10.1) (2026-12-28)

### Bug Fixes

* **speaches-stt:** a listed name may only replace words that sound like it ([#33](https://github.com/ai-nd-co/agent-tools/issues/33)) ([950e835](https://github.com/ai-nd-co/agent-tools/commit/950e83500453d9fe774976ec4d387045c280018d))

## [0.10.0](https://github.com/ai-nd-co/agent-tools/compare/py-v0.9.2...py-v0.10.0) (2026-12-25)

### Features

* **speaches-stt:** mark speech Whisper could not read; give up on a switched-off LLM in 1 s ([#32](https://github.com/ai-nd-co/agent-tools/issues/32)) ([b1d73e9](https://github.com/ai-nd-co/agent-tools/commit/b1d73e955ad3076f882e0662a52e04bb00063d8d))

## [0.9.2](https://github.com/ai-nd-co/agent-tools/compare/py-v0.9.1...py-v0.9.2) (2026-12-21)

### Bug Fixes

* **speech-stt:** per-chunk Whisper fallback and 600-word punctuation cap ([#31](https://github.com/ai-nd-co/agent-tools/issues/31)) ([20178b7](https://github.com/ai-nd-co/agent-tools/commit/20178b7a1cf8e35b458d8b257e8afd918ed721db))

## [0.9.1](https://github.com/ai-nd-co/agent-tools/compare/py-v0.9.0...py-v0.9.1) (2026-12-17)

### Bug Fixes

* **zcode:** accept read-only grants on the Desktop 4.x store ([#29](https://github.com/ai-nd-co/agent-tools/issues/29)) ([435d14e](https://github.com/ai-nd-co/agent-tools/commit/435d14e9dfbc64e6bbce8955e336fd1898b76253))

## [0.9.0](https://github.com/ai-nd-co/agent-tools/compare/py-v0.8.1...py-v0.9.0) (2026-12-17)

### Features

* **zcode:** relay V2 terminal for ZCode Desktop 4.x (CLI 0.18.0) ([#28](https://github.com/ai-nd-co/agent-tools/issues/28)) ([700e8e9](https://github.com/ai-nd-co/agent-tools/commit/700e8e9eecd36173627dc9f89e07f784ccf37b1e))

## [0.8.1](https://github.com/ai-nd-co/agent-tools/compare/py-v0.8.0...py-v0.8.1) (2026-12-17)

### Bug Fixes

* **zcode:** admit only verified ZCode versions and name the relay V2 migration ([7d41707](https://github.com/ai-nd-co/agent-tools/commit/7d417071ff10574bf5df8fed896dd10862b2468d))
* **zcode:** forget discovered targets after an incomplete catalog refresh ([042ed73](https://github.com/ai-nd-co/agent-tools/commit/042ed7386f2582e11258263b70445965730a4e66))
* **zcode:** forget discovered targets on any failed catalog refresh ([9e19adf](https://github.com/ai-nd-co/agent-tools/commit/9e19adf74da312bcb1db66ab1cdfc14f06c8d44d))
* **zcode:** harden catalog rediscovery per codex audit ([2433bed](https://github.com/ai-nd-co/agent-tools/commit/2433bed9efac72e28743062e088b31ec50fa3dc4))
* **zcode:** keep catalog discovery a nonfatal read that never moves a binding ([4adbb1d](https://github.com/ai-nd-co/agent-tools/commit/4adbb1d914e9ed8a102ba5f70a56593163404d16))
* **zcode:** let discovery bindings follow the catalog like Desktop does ([f9f3d51](https://github.com/ai-nd-co/agent-tools/commit/f9f3d516a1f90422de5f4fb1e41cf21c09f14657))
* **zcode:** rediscover a saved conversation before judging it out of scope ([0d8e120](https://github.com/ai-nd-co/agent-tools/commit/0d8e120d307a8244ae676d24bdad08463970db73))
* **zcode:** rediscover a saved subscription too, not only calls ([14f04f1](https://github.com/ai-nd-co/agent-tools/commit/14f04f191a7489d8f868eb8ff0aa3033e6b53fe1))
* **zcode:** reject a malformed V4 command type instead of crashing ([093796a](https://github.com/ai-nd-co/agent-tools/commit/093796a859e9ce4d8f0938a1ba4fc343f480bbda))
* **zcode:** split an unclean version probe from a mismatch, tighten V2 detection ([d4a7c49](https://github.com/ai-nd-co/agent-tools/commit/d4a7c49acb0007baffa7d07634c816dff796774a))

## [0.8.0](https://github.com/ai-nd-co/agent-tools/compare/py-v0.7.6...py-v0.8.0) (2026-12-17)

### Features

* add worklog analysis command ([041e97c](https://github.com/ai-nd-co/agent-tools/commit/041e97cf6c93a79e2eda26c53cc1b07c8e2341de))
* **computer:** full Windows computer-use CLI - UIA/semantic actions, screenshots+provenance, native OCR, guarded physical input, consequence deltas (tasks 266-322 line) ([98a801a](https://github.com/ai-nd-co/agent-tools/commit/98a801a24327c34e57e68cc013da3b59bd478a11))
* **docker:** lora-train image - training image + gcc + run 38's hash-pinned stack (Liger / torch.compile, no run-time installs) ([#18](https://github.com/ai-nd-co/agent-tools/issues/18)) ([16b8dc5](https://github.com/ai-nd-co/agent-tools/commit/16b8dc5bd47f0fe8362f770744aa7c79fe2e666f))
* **docker:** speaches-stt image with cuBLAS 12.9 for the RTX 50-series card ([974849a](https://github.com/ai-nd-co/agent-tools/commit/974849a84acba10e2c3263b7d00d20e2974e698a))
* **docker:** speaches-stt v2 — int8 on CTranslate2 4.8.3, admission control, language-ID listener ([be42ebe](https://github.com/ai-nd-co/agent-tools/commit/be42ebedf94c023140658087722362494597213e))
* **docker:** vllm-llmcompressor image (vLLM 0.35.0 + llm-compressor 0.15.0, hash-pinned) for Prosell's speed screening ([#16](https://github.com/ai-nd-co/agent-tools/issues/16)) ([a1d3348](https://github.com/ai-nd-co/agent-tools/commit/a1d33484fee7c33b9da5a84401e1efdfac8378be))
* **speaches-stt:** context correction mode for the punctuation pass ([e50c87c](https://github.com/ai-nd-co/agent-tools/commit/e50c87c096a97d5e993b368e1074ce9649ddc1ad))
* **speaches-stt:** GS_WHISPER_BATCH_SIZE, to bound a long recording's GPU transient ([cb83d1d](https://github.com/ai-nd-co/agent-tools/commit/cb83d1d01f50b68924211b428a7392260caa41f1))
* **speaches-stt:** optional LLM punctuation pass with a word-for-word guard ([ee4aac6](https://github.com/ai-nd-co/agent-tools/commit/ee4aac614870276e31cd161e85c9e249586eda3d))
* **speaches-stt:** paragraphs in long transcripts, under the same word guard ([1293263](https://github.com/ai-nd-co/agent-tools/commit/1293263b9b0906d16d12748c2026ec7160aebabd))
* **speech-stt:** run Kokoro TTS on the CPU with 4 onnxruntime threads ([#11](https://github.com/ai-nd-co/agent-tools/issues/11)) ([30502c3](https://github.com/ai-nd-co/agent-tools/commit/30502c33ae155542cc0246a4f4607b953603cdc7))
* **speech-stt:** strip hesitation sounds after context correction ([#10](https://github.com/ai-nd-co/agent-tools/issues/10)) ([fdad512](https://github.com/ai-nd-co/agent-tools/commit/fdad5123f869a81cd60d0711860fa9d6dc96983e))
* **tts:** synthesize on the office speech cluster; tts-server as the cluster's Russian voice (Silero eugene) ([#2](https://github.com/ai-nd-co/agent-tools/issues/2)) ([a78801f](https://github.com/ai-nd-co/agent-tools/commit/a78801f121172de1129f96a78f898cb10e888a68))
* **tts:** TTSify service stack - kokoro/silero engines, owner-logon startup+lifecycle surface, health re-probe with deadline socket (tasks 290-319+F7 line) ([4416930](https://github.com/ai-nd-co/agent-tools/commit/4416930871505177cce9a3a0c832f63d04c9b8be))
* **zcode+onboarding:** ZCode relay/bridge client (Task320 line), voice onboarding setup/status/pair + QR (Task323), voxflow adb helper, ollama transform ([5736cca](https://github.com/ai-nd-co/agent-tools/commit/5736cca2daea59ca4848a5c583339969e9f9d678))
* **zcode:** expose bounded native session replay cursors ([a1daef7](https://github.com/ai-nd-co/agent-tools/commit/a1daef7f378389ba15b0a22b8d71a3fff32c8f71))
* **zcode:** prepare owner login and bounded bridge wrapper ([d152922](https://github.com/ai-nd-co/agent-tools/commit/d152922ea0e5d00b03b73378ede49f4889cfb327))
* **zcode:** prepare protected runtime and disabled startup task ([5de133c](https://github.com/ai-nd-co/agent-tools/commit/5de133c30180679085c5815388b19675fbc4953d))
* **zcode:** recover turns from canonical V4 history rows ([110b54d](https://github.com/ai-nd-co/agent-tools/commit/110b54de1a2ecafeef9f9c9c42604d82fd95f915))

### Bug Fixes

* **deps:** declare tzdata on Windows so worklog can load Asia/Tashkent ([#20](https://github.com/ai-nd-co/agent-tools/issues/20)) ([422052b](https://github.com/ai-nd-co/agent-tools/commit/422052bbb3bcbb51e71766bac8be2c3a5182dbc1))
* **speaches-stt:** admission in the event loop, bounded inputs, model admin refused (Codex audit) ([cb7f82e](https://github.com/ai-nd-co/agent-tools/commit/cb7f82e3223a8ecdcd48e254179c6bbd81cdf910))
* **speaches-stt:** apostrophes before NFKC, ё folded, moves only across numbers or negations (Codex round 5) ([48fba87](https://github.com/ai-nd-co/agent-tools/commit/48fba87fb8132ab22fbbf4f826e5c1f04c0dcb15))
* **speaches-stt:** bound and account the correction check (Codex round 1) ([21dc5fd](https://github.com/ai-nd-co/agent-tools/commit/21dc5fddaa6bcd9f1dfc7dcf25c909c2f6c638db))
* **speaches-stt:** character-based answer budget; unchanged means same layout (Codex) ([4a9080e](https://github.com/ai-nd-co/agent-tools/commit/4a9080e8909c212bc9b485dd522fed7563745613))
* **speaches-stt:** close guard bypasses found in Codex round 4 ([38d8053](https://github.com/ai-nd-co/agent-tools/commit/38d80536a8a3c2a64bd0c50f9c54352cce78df6f))
* **speaches-stt:** harden the punctuation pass (Codex round 1) ([9c01c57](https://github.com/ai-nd-co/agent-tools/commit/9c01c5734485393140c81e99a99a0b0391b2b61c))
* **speaches-stt:** linear move check; complete Russian number forms (Codex round 6) ([7b40175](https://github.com/ai-nd-co/agent-tools/commit/7b40175638ceaa5186f08fc27dac7c146bfb574d))
* **speaches-stt:** no await in the admission cleanup; batch_size by position too (Codex rounds 5-6) ([d7898c3](https://github.com/ai-nd-co/agent-tools/commit/d7898c33ec4fa6091366db9874b012567620b91f))
* **speaches-stt:** punctuation pass cleanup and LLM read bounds (Codex round 3) ([c3b112d](https://github.com/ai-nd-co/agent-tools/commit/c3b112dc2be6983ddfa54360315a3d49c1652b28))
* **speaches-stt:** punctuation pass task lifecycle and bounds (Codex round 2) ([fcde8fe](https://github.com/ai-nd-co/agent-tools/commit/fcde8fe460ffda53eea5e6b1b1259ec6e0cd8771))
* **speaches-stt:** refuse corrections that flip numbers, negations or content ([8cc6fb9](https://github.com/ai-nd-co/agent-tools/commit/8cc6fb94db83f3a4f9db0f64398069dc5606f3ec))
* **speaches-stt:** retrieve a cancelled worker's error; keep spoken tags (Codex round 2) ([c262390](https://github.com/ai-nd-co/agent-tools/commit/c262390cb2fab2209a7474b312b851a6726ed45f))
* **speaches-stt:** spoken transcript tags are kept whatever their case (Codex round 3) ([62ee165](https://github.com/ai-nd-co/agent-tools/commit/62ee1655c813044818bd8c02abfe52cf96040827))
* **speaches-stt:** одною and тысячею are number words (Codex round 7) ([760a166](https://github.com/ai-nd-co/agent-tools/commit/760a166f71ae72ee9ff933f4f2a1232233f5fb92))
* **speech-stt:** stop context correction rewriting Fortex as Codex or vox-flow ([#13](https://github.com/ai-nd-co/agent-tools/issues/13)) ([4d9e0ed](https://github.com/ai-nd-co/agent-tools/commit/4d9e0ed523b5efa96bb976b2c145ac44b2cf6bca))
* **tts:** default the speech cluster URL to speech.k8s.ai-nd.co ([#17](https://github.com/ai-nd-co/agent-tools/issues/17)) ([cd58aef](https://github.com/ai-nd-co/agent-tools/commit/cd58aefca776a5de57409cf61afb454333d02d30))
* **tts:** keep synthesis dependencies out of the supervisor ([43f04ed](https://github.com/ai-nd-co/agent-tools/commit/43f04ed156ac2291acfbb35fad5578afb227b180))
* **tts:** read Latin words and digits aloud in Russian speech ([#9](https://github.com/ai-nd-co/agent-tools/issues/9)) ([af48478](https://github.com/ai-nd-co/agent-tools/commit/af4847884c073e45b14502a2f4277430d70dbc43)), closes [#41](https://github.com/ai-nd-co/agent-tools/issues/41) [PR#41](https://github.com/ai-nd-co/PR/issues/41)
* **tts:** reuse warmed models and preserve torch threading ([bf1984a](https://github.com/ai-nd-co/agent-tools/commit/bf1984a037fe68bfc78adcc904673ab2c2953cfa))
* **tts:** stop native Windows inspection type-cache leaks ([8926c43](https://github.com/ai-nd-co/agent-tools/commit/8926c432d0310b0d8d145f42a109952d971d5b96))
* **tts:** tolerate brief Windows state-file reader locks ([1bb8892](https://github.com/ai-nd-co/agent-tools/commit/1bb88927bf2183e729e1d271c90e5bcc38354c86))
* **voice:** preserve inherited owner access in private directories ([c6323be](https://github.com/ai-nd-co/agent-tools/commit/c6323be95b6b7ba20693d9dc7235cbe972f5e1de))
* **vox:** recover ZCode relay and create durable tasks in chosen folders ([5dbd14e](https://github.com/ai-nd-co/agent-tools/commit/5dbd14e06c637d183d0836727e32e622cb5dd171))
* **zcode:** accept protected pairing files written by elevated desktop ([8bb932d](https://github.com/ai-nd-co/agent-tools/commit/8bb932dc5034a6448bfad5005d0a1a6d82fad2e9))
* **zcode:** correlate canonical history with persisted runtime anchors ([5a11ee5](https://github.com/ai-nd-co/agent-tools/commit/5a11ee51b038b58b5a6ab136774e84fc20c8256a))
* **zcode:** expose scoped rename and guarded execution stop ([4f19f6c](https://github.com/ai-nd-co/agent-tools/commit/4f19f6cf1648aad2e0a23f07f3f0e2eb67a463b3))
* **zcode:** recover transient relay handshake failures ([d5c482d](https://github.com/ai-nd-co/agent-tools/commit/d5c482dfe9d2bd5b044ac9b5943bb14ba57aadb9))
* **zcode:** type the bridge modules, harden history row checks, reset PSModulePath in startup scripts ([57480d8](https://github.com/ai-nd-co/agent-tools/commit/57480d86c7304a35569f6f624aa573aa29202b04))

## [0.7.6](https://github.com/ai-nd-co/agent-tools/compare/py-v0.7.5...py-v0.7.6) (2026-06-01)

### Bug Fixes

* **release:** use kebab-case verify-metadata input ([a6ea876](https://github.com/ai-nd-co/agent-tools/commit/a6ea876f37b9d37ae09facbf9d6847a1ca5435a9))

## [0.7.5](https://github.com/ai-nd-co/agent-tools/compare/py-v0.7.4...py-v0.7.5) (2026-06-01)

### Bug Fixes

* **release:** disable metadata verification for pypi publish ([b14c93d](https://github.com/ai-nd-co/agent-tools/commit/b14c93d296a3899219998068b40aaa5c78c985bd))

## [0.7.4](https://github.com/ai-nd-co/agent-tools/compare/py-v0.7.3...py-v0.7.4) (2026-06-01)

### Bug Fixes

* **ci:** remove duplicate hook helper ([5c00c9d](https://github.com/ai-nd-co/agent-tools/commit/5c00c9d2d990f3bb51c4c9c326397f515ccfcdfc))
* **ci:** satisfy release lint checks ([8674030](https://github.com/ai-nd-co/agent-tools/commit/8674030b41129955f3fcc0c116c231fa30f2cd32))
* **integration:** make checkbox install and uninstall integrations ([0552210](https://github.com/ai-nd-co/agent-tools/commit/0552210bbc929cab1fc24ff1f40847ea952a8ac6))

## [0.7.3](https://github.com/ai-nd-co/agent-tools/compare/py-v0.7.2...py-v0.7.3) (2026-04-20)

### Bug Fixes

* **ui:** keep integration toggle available when installed ([b22334b](https://github.com/ai-nd-co/agent-tools/commit/b22334bce68239d2c04bea7f08f0b142f43c84b5))

## [0.7.2](https://github.com/ai-nd-co/agent-tools/compare/py-v0.7.1...py-v0.7.2) (2026-04-18)

### Bug Fixes

* make codex notify integration portable ([c9f8aa3](https://github.com/ai-nd-co/agent-tools/commit/c9f8aa3c1de882c58e2da2919ccd5ecfcfb18477))
* **ui:** avoid blocked controller port on windows ([a594a1c](https://github.com/ai-nd-co/agent-tools/commit/a594a1cf003c1dd8b9c37028dadb88b7d30a06a9))

## [0.7.1](https://github.com/ai-nd-co/agent-tools/compare/py-v0.7.0...py-v0.7.1) (2026-04-17)

### Bug Fixes

* default ttsify reasoning to medium ([1adc679](https://github.com/ai-nd-co/agent-tools/commit/1adc67919fe020fa286a546c90c485e881b1116f))

## [0.7.0](https://github.com/ai-nd-co/agent-tools/compare/py-v0.6.0...py-v0.7.0) (2026-04-17)

### Features

* log stage timings for transform and tts ([9c1306f](https://github.com/ai-nd-co/agent-tools/commit/9c1306f5da3f567cb6e050703674ba1e1529be2c))

## [0.6.0](https://github.com/ai-nd-co/agent-tools/compare/py-v0.5.2...py-v0.6.0) (2026-04-17)

### Features

* focus controller when playback starts ([695e536](https://github.com/ai-nd-co/agent-tools/commit/695e53630939ec7216257307efe916d26b33eb7d))

## [0.5.2](https://github.com/ai-nd-co/agent-tools/compare/py-v0.5.1...py-v0.5.2) (2026-04-17)

### Bug Fixes

* stop skipped queue items from resuming later ([e353035](https://github.com/ai-nd-co/agent-tools/commit/e353035eb2f6fa2d3e5852c694f1ec9655bf461e))

## [0.5.1](https://github.com/ai-nd-co/agent-tools/compare/py-v0.5.0...py-v0.5.1) (2026-04-17)

### Bug Fixes

* force utf-8 for hook payload parsing ([3ba0501](https://github.com/ai-nd-co/agent-tools/commit/3ba05010a98a8dd868fe409fb510a2772a4673c0))

## [0.5.0](https://github.com/ai-nd-co/agent-tools/compare/py-v0.4.0...py-v0.5.0) (2026-04-16)

### Features

* add claude code integration and transform controls ([a748070](https://github.com/ai-nd-co/agent-tools/commit/a748070dfe4b467c644ae4dbd18701807f34160e))

### Bug Fixes

* allow agent-tools to work with any available backend ([18b2f83](https://github.com/ai-nd-co/agent-tools/commit/18b2f835842dd0390c138c8713635ebcfc8e86a7))
* pass ci type checks for backend fallback ([299feb8](https://github.com/ai-nd-co/agent-tools/commit/299feb84548db8be91b28dd8c48f5ea31b65ac36))
* repair pytorch stack installation for Python 3.11 ([cb712ee](https://github.com/ai-nd-co/agent-tools/commit/cb712ee61d0d63a5bd3be0884b4b1309165268e7))

## [0.4.0](https://github.com/ai-nd-co/agent-tools/compare/py-v0.3.0...py-v0.4.0) (2026-04-15)

### Features

* refine TTS time guidance ([3834ae8](https://github.com/ai-nd-co/agent-tools/commit/3834ae86e08f4b5083b4fdecd585b9aa7c299a47))

## [0.3.0](https://github.com/ai-nd-co/agent-tools/compare/py-v0.2.0...py-v0.3.0) (2026-04-15)

### Features

* add codex notify playback integration ([3ac3d8b](https://github.com/ai-nd-co/agent-tools/commit/3ac3d8b1b4f25499aeb1b2d5e747478c1b18091b))
* improve tts rewrite guidance ([a2a8e34](https://github.com/ai-nd-co/agent-tools/commit/a2a8e3445896565664d61197c163395a747709a0))

### Bug Fixes

* ignore torch imports in mypy ([c2c0894](https://github.com/ai-nd-co/agent-tools/commit/c2c0894f6c33ae4e8329866a8c53121c59c6b568))
* improve queue navigation and tts speed controls ([6974098](https://github.com/ai-nd-co/agent-tools/commit/6974098ec5bd2d705e0f09b1d33a3abb6b1a0239))

## [0.2.0](https://github.com/ai-nd-co/agent-tools/compare/py-v0.1.3...py-v0.2.0) (2026-04-14)

### Features

* add ttsify playback queue and desktop controller ([31dd029](https://github.com/ai-nd-co/agent-tools/commit/31dd02953ed6c4ae6cec9e63cd6639731ac4c96a))

## [0.1.3](https://github.com/ai-nd-co/agent-tools/compare/py-v0.1.2...py-v0.1.3) (2026-04-14)

### Bug Fixes

* clarify semantic-release publish handoff ([175cbed](https://github.com/ai-nd-co/agent-tools/commit/175cbeda189ba83c09af4b1387dab12886d6fb65))

## [0.1.2](https://github.com/ai-nd-co/agent-tools/compare/py-v0.1.1...py-v0.1.2) (2026-04-14)

### Bug Fixes

* clarify automated release note in readme ([af9d06a](https://github.com/ai-nd-co/agent-tools/commit/af9d06a1b2b668c03385441c56a370432c932a1a))

# Changelog

All notable changes to this project will be documented in this file.

The automated semantic-release flow starts from the `py-v*` tag namespace.
Older `v0.1.x` tags predate that automation and are kept only as historical artifacts.
