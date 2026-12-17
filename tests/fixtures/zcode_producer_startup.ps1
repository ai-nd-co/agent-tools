param([string]$Helper,[string]$Scenario,[string]$FixtureRoot)
$ErrorActionPreference='Stop'
$env:NODE_OPTIONS='fixture injection must not reach producer'
$env:NODE_PATH='C:\fixture\mutable'
$env:ELECTRON_RUN_AS_NODE='1'
$global:Task354Launches=0
$global:Task354FixtureExe=Join-Path $FixtureRoot 'ZCode.exe'
[IO.File]::WriteAllText($global:Task354FixtureExe,'disposable non-executable identity fixture')
# .NET, not Get-FileHash: the inherited PSModulePath stays as the caller left it, so the helper's own
# reset (zcode_producer_startup.ps1:9) is what makes its cmdlets resolve.
$hash=[BitConverter]::ToString([Security.Cryptography.SHA256]::Create().ComputeHash(
    [IO.File]::ReadAllBytes($global:Task354FixtureExe))).Replace('-','').ToLowerInvariant()
$owner=[Security.Principal.WindowsIdentity]::GetCurrent().User.Value
function Start-Process { param($FilePath,$WorkingDirectory,$WindowStyle)
    if($env:NODE_OPTIONS -or $env:NODE_PATH -or $env:ELECTRON_RUN_AS_NODE) {throw 'inherited producer injection'}
    if($FilePath -ne $global:Task354FixtureExe -or $WindowStyle -ne 'Hidden') {throw 'bad fixture launch'}
    $global:Task354Launches++
}
function Get-CimInstance { param($ClassName,$Filter)
    if($Scenario -eq 'Absent' -or ($Scenario -eq 'Launch' -and $global:Task354Launches -eq 0)) {return @()}
    $desktop=[pscustomobject]@{Name='ZCode.exe';CommandLine='ZCode.exe';ExecutablePath=$global:Task354FixtureExe;ProcessId=$PID;ParentProcessId=1;SessionId=[Diagnostics.Process]::GetCurrentProcess().SessionId}
    if($Scenario -eq 'Medium') {$desktop.ProcessId=0}
    if($Scenario -eq 'Foreign') {$desktop.ExecutablePath='C:\foreign\ZCode.exe'}
    if($Scenario -eq 'Multiple') {return @($desktop,$desktop)}
    $hostProcess=[pscustomobject]@{Name='ZCode.exe';CommandLine='--type=utility node.mojom.NodeService';ExecutablePath=$global:Task354FixtureExe;ProcessId=$PID;ParentProcessId=$PID;SessionId=$desktop.SessionId}
    $backend=[pscustomobject]@{Name='ZCode.exe';CommandLine='ZCode.exe zcode.cjs app-server';ExecutablePath=$global:Task354FixtureExe;ProcessId=$PID;ParentProcessId=$PID;SessionId=$desktop.SessionId}
    if($Scenario -like 'Desktop4*') {
        # Desktop 4.x: NodeService host -> zcode-runtime-host.exe -> ZCode.exe running the pinned
        # CLI's app-server with quoted arguments; plugin hosts below the app-server.
        $cli=Join-Path $FixtureRoot 'resources\glm\zcode.cjs'
        $runtime=[pscustomobject]@{Name='zcode-runtime-host.exe';CommandLine='zcode-runtime-host.exe';ExecutablePath=(Join-Path $FixtureRoot 'resources\tools\runtime-host\zcode-runtime-host.exe');ProcessId=$PID;ParentProcessId=$PID;SessionId=$desktop.SessionId}
        $backend.CommandLine="`"$($global:Task354FixtureExe)`" `"$cli`" `"app-server`" `"--stdio`" `"--surface`" `"desktop`""
        $backend.ParentProcessId=$PID
        $plugin=[pscustomobject]@{Name='ZCode.exe';CommandLine="`"ZCode.exe`" `"$cli`" __zcode-plugin-host server.mjs";ExecutablePath=$global:Task354FixtureExe;ProcessId=$PID;ParentProcessId=$PID;SessionId=$desktop.SessionId}
        switch($Scenario) {
            'Desktop4Medium' {$backend.ProcessId=0}
            'Desktop4MediumRuntime' {$runtime.ProcessId=0;$backend.ParentProcessId=0}
            'Desktop4Orphan' {$backend.ParentProcessId=999999}
            'Desktop4ForeignCli' {$backend.CommandLine=$backend.CommandLine.Replace($cli,'C:\other\zcode.cjs')}
            'Desktop4RootArgument' {$desktop.CommandLine="ZCode.exe --open $cli"}
        }
        return @($desktop,$hostProcess,$runtime,$backend,$backend,$plugin)
    }
    return @($desktop,$hostProcess,$backend)
}
$operation=if($Scenario -in @('Launch','Medium','Foreign','Multiple')) {'Start'}else{'Probe'}
$topology=if($Scenario -like 'Desktop4*') {@{Topology='V2';ZCodeCli=(Join-Path $FixtureRoot 'resources\glm\zcode.cjs')}} else {@{}}
& $Helper -Operation $operation -Executable $global:Task354FixtureExe -Sha256 $hash -OwnerSid $owner -TimeoutSeconds 1 @topology
@{launches=$global:Task354Launches}|ConvertTo-Json -Compress
exit 0
