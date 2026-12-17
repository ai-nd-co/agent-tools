# ZCode owner-login wrapper preparation

`agent_tools.zcode_startup` uses the existing bridge start/status/stop/retire contracts. The producer helper proves the installed Desktop root and its Electron Node host/app-server children are High under the same interactive owner. Electron also uses ZCode.exe for app-server children; executable name alone is not a Desktop identity. An existing Medium, unknown or ambiguous producer is refused without replacement. A missing producer may be launched once using its pinned installed executable; backend readiness must appear within 60 seconds. No GUI sign-in automation or engine CLI invention is involved.

The wrapper owns crash retries at 10/30/60 seconds, resetting after five stable minutes. The bridge retains its own relay reconnection logic; the wrapper does not restart reconnecting or authentication/config/identity-failed generations. A clean bridge stop ends the episode. An episode-bound stop request interrupts backoff; the CLI waits for exact wrapper release and bridge release before returning stopped. No port/PID kill is added. Producer Desktop is never stopped by bridge lifecycle operations.

Prepared entry points:

- `python -m agent_tools.zcode_startup run --root <enrolled-bridge-root> --producer <canonical-ZCode.exe> --producer-sha256 <sha256> --owner-sid <owner-SID>`
- `python -m agent_tools.zcode_startup status --root <enrolled-bridge-root>`
- `python -m agent_tools.zcode_startup stop --root <enrolled-bridge-root>`

These are source preparation commands, not an activation instruction. `render_task_xml` produces a disabled owner-logon InteractiveToken/HighestAvailable definition with no Scheduler restart loop and no hard termination. It does not register a task. The dedicated stop command must release the wrapper/bridge before a task is disabled or removed. Status reports the wrapper and bridge separately; a running wrapper does not claim authenticated readiness.

Remaining activation preparation:

1. Integrate final Task352 bridge/relay bytes and the enrolled bridge configuration into a fresh protected package. The package builder and complete Python/dependency fixture now exist; no mutable repository, user-writable venv or unprotected Python startup/import path may become a Highest task action. Bootstrap refuses a bridge interpreter/module path outside its package.
2. The disabled registration/receipt/removal helper and real task-owned High/Medium/write-refusal/foreign-task fixtures are implemented. Final supervised bridge stop/no-respawn and authenticated backend readiness still require the enrolled final backend package. Producer tests do not launch real ZCode.
3. Reuse enrolled relay/workspace identity and its private endpoint. Do not generate new production credentials, alter history or point at Codex/TTS ports. Stop/cutover of the existing producer and live ZCode activation require the separately coordinated activation gate. Actual logoff/logon is a separate proof from manual Scheduler start.

The wrapper does not replace the existing bridge service with a new generic daemon. A wrapper crash leaves the existing bridge's ownership/lifecycle records intact; recovery must inspect them. Do not treat raw Scheduler termination as successful contained bridge stop.

Package preparation after the 4300a25 source milestone:

- `zcode_startup_package.prepare_package` copies a base Windows Python runtime, a supplied complete dependency environment, and AgentTools source into a new directory. It excludes ambient base site-packages and bytecode, refuses editable/unapproved .pth hooks, hashes every file and uses the CWR Task354 admin/SYSTEM-write, owner-read ACL helper including ancestor replacement checks. Supply a lean dependency environment with the declared bridge import closure; do not pass a development venv containing editable imports.
- Immutable settings contain exactly ownerSid, bridgeRoot, bridgeConfigSha256, producer and producerSha256. No credentials enter the package manifest. The protected launcher verifies all listed bytes and rejects unlisted files before Python starts. Both wrapper and bridge child use `-I -B`; inherited Python/Node/Electron injection variables are cleared at the relevant launch boundary.
- `prepare_task_receipt(package, manifest_sha256, owner_sid, destination)` verifies the package and cold imports, then writes a new protected receipt for a disabled owner-logon definition. Use its SHA256 with `zcode_startup_task.ps1 -Operation InstallDisabled|Query|RemoveDisabled -ReceiptRoot <root> -ReceiptSha256 <digest> -OwnerSid <sid>`. The helper saves exact normalized registered XML and refuses foreign, active or changed task removal. An interrupted registration without its saved XML is an explicit refusal requiring inspection, not permission to overwrite the task.
- No activation operation is exposed. Final package construction must use the final bridge bytes and prepared/enrolled config; the retained native fixtures intentionally have no enrolled bridge config. Manual fixture starts prove tokens/ACL boundaries, not actual owner logoff/logon or production bridge readiness.

## Supported ZCode versions

`SUPPORTED_ZCODE_VERSIONS` in `zcode_bridge.py` lists the ZCode CLI versions the bridge has been verified against. `bridge prepare` refuses any other installed version with `zcode_version_mismatch` and names it, and a config whose `zcodeVersion` is outside the list does not load (`config_invalid`).

Today the list is only `0.16.5` (ZCode Desktop 3.x). ZCode Desktop 4.0.0 (CLI 0.18.0) replaced the external relay the bridge authenticates to:

- 3.x: the Desktop pairs with the relay as a device. It keeps `webRemoteControlExternalRelayDevice.deviceSid` in `~/.zcode/v2/setting.json` and the encrypted `web-remote-control:external-relay:pass_hash` in `credentials.json`. The bridge loads both and answers the relay's `auth_challenge` with an HMAC proof as role `terminal`.
- 4.x (relay V2): the Desktop gets a short-lived relay token with the signed-in Z.ai user's JWT (`POST <origin>/api/v1/remote/token`, `{role: device|terminal}`) and connects with `?token=…&mid=…`. `auth_init` carries no role, and there is no challenge. The device record moves to `webRemoteControlRelayV2Device` (`deviceSid`, `endpointOrigin`, `userId`), and starting remote control deletes the V1 pairing and `pass_hash`.

The data plane behind the relay did not change in 4.0.0 or 4.2.1. That covers the `bootstrap-request`, `workspace-bridge-open` and `workspace-reconnect-request` operations, `rpc-frame`/`rpc-frame-ack` framing, the `zcode-task` and `zcode-agent` channels, and conversation protocol 3 with `web-remote-replayable`. Only `zcode-task.closeTask` is gone, and Vox does not call it. On a 4.x Desktop the bridge stops with `relay_pair_v2_unsupported`, or with `relay_pair_incomplete` when no pairing is stored at all. Admitting 0.18.x needs a relay V2 terminal client, verified live, before the version is added to the list.

Every ZCode update also changes the CLI and `ZCode.exe` bytes that the config and package pin. An enrolled bridge then fails at config load with `zcode_identity_drift`, and the owner-logon task exits 2 at each logon. The home-pc bridge failed this way after the 2026-11-22 update and nobody noticed until 2026-12-17. After any ZCode update, check the task's last result and the bridge `status`.

## Re-enrollment after a pinned-byte change

An enrolled home-pc keeps running the bytes sealed in its protected package. Changing the source does not change that package; the new bytes run only after the steps below. Not yet validated on home-pc: rehearse them and check each result before activation, which needs separate authorization.

What is pinned:

- Bridge `config.json` (`prepare_bridge`): SHA-256 of `zcode_bridge.py`, `__init__.py`, `zcode_relay.py`, `voice_onboarding.py`, `tts_startup.py`, the interpreter and the ZCode CLI, plus their paths. `prepare` never rewrites an existing config: identical settings return `already_prepared`, and drifted module bytes fail with `module_identity_drift`.
- `workspace-identity.json` in the bridge root: the config SHA-256 and the relay workspace key/identity. A new config digest causes `workspace_identity_drift` until it is re-pinned.
- Package `startup.json`: the raw `config.json` SHA-256. `manifest.json` lists every copied file, including all of `app/agent_tools` (every `.ps1`, among them `zcode_startup_task.ps1`), `launch.ps1`, `protect.ps1` and `bootstrap.py`. The scheduled-task receipt pins the package path and manifest digest.

Steps:

1. Record the live package root and manifest digest, receipt root and digest, owner SID, bridge root, `serverId` and identity fingerprint, ZCode CLI path, producer path and SHA-256, endpoint, workspace and `allowWorkspaceSelection`. Do not assume the package recorded in an older activation report is still the live one. Choose a time when no Vox client is active.
2. Run `<old-package>/runtime/python.exe -I -B <old-package>/bootstrap.py stop`, then `status`. Confirm the wrapper, bridge and listener are released. Retire a stale generation only with `retire`. If the old config no longer loads (for example `zcode_identity_drift` after a ZCode update), `stop`, `status` and `retire` all fail, because each one loads the config. In that case prove release by inspection instead. Check that no process command line contains the package root, `zcode_bridge` or `zcode_startup`, and that the bridge port has no listener in both `Get-NetTCPConnection -State Listen` and `netstat -ano`, with sshd on :22 visible as a control. Disable the task (see "Scheduled task over ssh"), then confirm `zcode_startup_task.ps1 -Operation Query` with the old receipt reports `exactDisabled`. Do not stop ZCode Desktop.
3. To keep the phone's saved profile working, keep the bridge root's bearer and identity files. First confirm both files exist and are valid: if either is missing, `prepare` creates a new one, and a new bearer invalidates the phone's saved token even when the server ID stays the same. Do not move, copy back or rewrite them; that changes their fingerprints. Confirm `stop-request.json` is absent. Move `config.json` and `workspace-identity.json` to a protected backup, and do not delete them, because rollback restores both. An empty or new root creates new credentials and a new server ID, so the phone must then be enrolled again.
   - A `runtime-state.json` left by a dead generation (for example `phase=fatal`) can be cleared only by `retire`, which needs a loadable config. When the config does not load, read the recorded `process_pid` and `process_creation_time_ns`. Prove that no live process has that PID with that creation time, then move the file into the same protected backup.
   - `startup-wrapper.json` and `startup-wrapper-stop.json` belong to the startup wrapper, and each records the config digest and episode it was written for. Prove that no live process has the recorded `runner_pid` with its `runner_created` time, then move both into the backup. A stop request only matches its own episode, so a stale one cannot stop a new wrapper, but moving it means the root holds only current state. Leave `lifecycle.lock` and `startup-wrapper.lock` in place.
4. Package inputs: `prepare_package` needs a base Windows CPython 3.11 or newer without `pyvenv.cfg` (the base's own site-packages are not copied), a lean site-packages, and AgentTools source. The site-packages must hold the bridge import closure (cryptography with cffi/pycparser, httpx with its dependencies, numpy, pywin32, typing_extensions) and no editable `.pth` hooks other than pywin32's. An existing package's `runtime/` can serve as the base: r11 ships CPython 3.11.9. A uv or `py` interpreter of another minor version changes the runtime. Declared dependencies outside the closure (qrcode, kokoro, tzdata) are not needed by the bridge, so confirm with the receipt's cold-import probe. Take the source from a clean export of the release tag (`git archive py-vX.Y.Z src/agent_tools`) or from the release wheel, never from a working checkout with local edits.
   Build twice at the same new absolute package path `P`. First build an unregistered staging package at `P` whose `bridgeConfigSha256` is a placeholder of 64 lowercase hexadecimal characters. Using `P/runtime/python.exe -I -B` with `P/app` first on the import path, run `agent_tools.zcode_bridge` as `bridge prepare --root <root> --bind <address> --port <port> --network tailscale --workspace <workspace> --json`. Add `--allow-workspace-selection` only if it was enabled, and add `--zcode-cli` if the enrolled CLI path is not the default. The result must have `code=prepared` and the recorded `serverId`. Hash the new `config.json`, move the staging package away intact, then build the final package at `P` from the same inputs with the real digest. The config's interpreter and module paths are inside `P`, and their hashes match the final package's files. Before going further, load the config and confirm those paths and hashes against `P`. `bootstrap.py probe` does not check them.
5. Run `prepare_task_receipt` for `P` into a new receipt root. Run `RemoveDisabled` with the old receipt, then `InstallDisabled` with the new receipt. `Query` must report `present` and `exactDisabled`.
6. In the authorized activation window, keep Vox disconnected. Check the producer first. The wrapper refuses an existing ZCode Desktop that runs at Medium integrity, and it never replaces one, so Davron closes Desktop (the wrapper then launches it once, High) or restarts it elevated himself. Remote tools must not close or start Desktop in his session. Then enable and start the task. Do not copy the old `workspace-identity.json`. The bridge writes a new one while connecting to the relay, before it reports `ready`, so a failed start can also leave one behind. Check the new file's `config_sha256` against the new config, and check that its `workspace_key` and `workspace_identity` equal the backed-up values. On any mismatch, stop and investigate.
7. Verify High/owner execution and bridge `ready` with the same server ID, workspace and capabilities. Then verify a read-only task list from the existing Vox profile. Finally verify a supervised stop that does not respawn, followed by a scheduled restart.

### Scheduled task over ssh

`zcode_startup_task.ps1` only installs, queries and removes a disabled task. Enabling, disabling and starting use the standard cmdlets from an elevated ssh session, which runs in session 0 and opens no window:

```powershell
Disable-ScheduledTask -TaskName 'ai-nd-co ZCode Owner Logon'
Enable-ScheduledTask  -TaskName 'ai-nd-co ZCode Owner Logon'
Start-ScheduledTask   -TaskName 'ai-nd-co ZCode Owner Logon'
Get-ScheduledTaskInfo -TaskName 'ai-nd-co ZCode Owner Logon'   # LastRunTime, LastTaskResult
```

After each change, run `Query` with the matching receipt. The task action is `powershell.exe -NoProfile -NonInteractive -File <P>\launch.ps1`, and it runs with an InteractiveToken in the owner's desktop session. The action has no `-WindowStyle Hidden`. The XML `Hidden` setting only hides the task in Task Scheduler's list. A start or logon can therefore flash a console window on his desktop, so start the task while he is present or with his OK.

Rollback depends on how far the cutover got:

1. While the new config is still in place: if the new wrapper is running, stop it with the new package's `bootstrap.py stop`. If it never started or has already exited, `stop` can return `wrapper_state_invalid` or `wrapper_stale`, and a failed stop does not prove release. In every case, check yourself that the wrapper, bridge and listener are gone. Retire only a stale bridge generation you have proved, under the config it belongs to. `runtime-state.json` and `stop-request.json` must be absent before configs are swapped.
2. If the new task was installed, disable it, confirm `Query` with the new receipt reports `exactDisabled`, and `RemoveDisabled` it with the new receipt. `InstallDisabled` refuses while a task with the same name exists.
3. Keep the failed replacement's `config.json` and `workspace-identity.json` in a separate backup, then restore the originals.
4. If the old task was removed, prepare a fresh receipt for the old package and manifest digest, then `InstallDisabled`, `Query`, enable, start and verify. A receipt root that already holds `registered.xml` is refused. If the old task was never removed, verify its existing registration and reuse it. If a registration is ambiguous or `registered.xml` is missing, inspect it first. Do not overwrite.

What rollback restores: the original package and config, which work only with the ZCode build they pinned. After a ZCode update has changed the pinned CLI or `ZCode.exe` bytes, rollback returns the bridge to the state it was in before the cutover. That state is down, failing with `zcode_identity_drift`, not a working bridge. A working rollback would also need the pinned ZCode build and producer hash restored. Rollback still keeps the bearer, the identity and therefore the `serverId`, so the phone's profile stays valid for a later attempt.
