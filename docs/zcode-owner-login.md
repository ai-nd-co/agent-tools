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

## Re-enrollment after a pinned-byte change

An enrolled home-pc keeps running the bytes sealed in its protected package. Changing the source does not change that package; the new bytes run only after the steps below. Not yet validated on home-pc: rehearse them and check each result before activation, which needs separate authorization.

What is pinned:

- Bridge `config.json` (`prepare_bridge`): SHA-256 of `zcode_bridge.py`, `__init__.py`, `zcode_relay.py`, `voice_onboarding.py`, `tts_startup.py`, the interpreter and the ZCode CLI, plus their paths. `prepare` never rewrites an existing config: identical settings return `already_prepared`, and drifted module bytes fail with `module_identity_drift`.
- `workspace-identity.json` in the bridge root: the config SHA-256 and the relay workspace key/identity. A new config digest causes `workspace_identity_drift` until it is re-pinned.
- Package `startup.json`: the raw `config.json` SHA-256. `manifest.json` lists every copied file, including all of `app/agent_tools` (every `.ps1`, among them `zcode_startup_task.ps1`), `launch.ps1`, `protect.ps1` and `bootstrap.py`. The scheduled-task receipt pins the package path and manifest digest.

Steps:

1. Record the live package root and manifest digest, receipt root and digest, owner SID, bridge root, `serverId` and identity fingerprint, ZCode CLI path, producer path and SHA-256, endpoint, workspace and `allowWorkspaceSelection`. Do not assume the package recorded in an older activation report is still the live one. Choose a time when no Vox client is active.
2. Run `<old-package>/runtime/python.exe -I -B <old-package>/bootstrap.py stop`, then `status`. Confirm the wrapper, bridge and listener are released. Retire a stale generation only with `retire`. Disable the task, then confirm `zcode_startup_task.ps1 -Operation Query` with the old receipt reports `exactDisabled`. Do not stop ZCode Desktop.
3. To keep the phone's saved profile working, keep the bridge root's bearer and identity files. First confirm both files exist and are valid: if either is missing, `prepare` creates a new one, and a new bearer invalidates the phone's saved token even when the server ID stays the same. Confirm `runtime-state.json` and `stop-request.json` are absent. Move `config.json` and `workspace-identity.json` to a protected backup, and do not delete them, because rollback restores both. An empty or new root creates new credentials and a new server ID, so the phone must then be enrolled again.
4. Build twice at the same new absolute package path `P`. First build an unregistered staging package at `P` whose `bridgeConfigSha256` is a placeholder of 64 lowercase hexadecimal characters. Using `P/runtime/python.exe -I -B` with `P/app` first on the import path, run `agent_tools.zcode_bridge` as `bridge prepare --root <root> --bind <address> --port <port> --network tailscale --workspace <workspace> --json`. Add `--allow-workspace-selection` only if it was enabled, and add `--zcode-cli` if the enrolled CLI path is not the default. The result must have `code=prepared` and the recorded `serverId`. Hash the new `config.json`, move the staging package away intact, then build the final package at `P` from the same inputs with the real digest. The config's interpreter and module paths are inside `P`, and their hashes match the final package's files. Before going further, load the config and confirm those paths and hashes against `P`. `bootstrap.py probe` does not check them.
5. Run `prepare_task_receipt` for `P` into a new receipt root. Run `RemoveDisabled` with the old receipt, then `InstallDisabled` with the new receipt. `Query` must report `present` and `exactDisabled`.
6. In the authorized activation window, keep Vox disconnected, then enable and start the task. Do not copy the old `workspace-identity.json`. The bridge writes a new one while connecting to the relay, before it reports `ready`, so a failed start can also leave one behind. Check the new file's `config_sha256` against the new config, and check that its `workspace_key` and `workspace_identity` equal the backed-up values. On any mismatch, stop and investigate.
7. Verify High/owner execution and bridge `ready` with the same server ID, workspace and capabilities. Then verify a read-only task list from the existing Vox profile. Finally verify a supervised stop that does not respawn, followed by a scheduled restart.

Rollback depends on how far the cutover got:

1. While the new config is still in place: if the new wrapper is running, stop it with the new package's `bootstrap.py stop`. If it never started or has already exited, `stop` can return `wrapper_state_invalid` or `wrapper_stale`, and a failed stop does not prove release. In every case, check yourself that the wrapper, bridge and listener are gone. Retire only a stale bridge generation you have proved, under the config it belongs to. `runtime-state.json` and `stop-request.json` must be absent before configs are swapped.
2. If the new task was installed, disable it, confirm `Query` with the new receipt reports `exactDisabled`, and `RemoveDisabled` it with the new receipt. `InstallDisabled` refuses while a task with the same name exists.
3. Keep the failed replacement's `config.json` and `workspace-identity.json` in a separate backup, then restore the originals.
4. If the old task was removed, prepare a fresh receipt for the old package and manifest digest, then `InstallDisabled`, `Query`, enable, start and verify. A receipt root that already holds `registered.xml` is refused. If the old task was never removed, verify its existing registration and reuse it. If a registration is ambiguous or `registered.xml` is missing, inspect it first. Do not overwrite.
