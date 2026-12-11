Add-Type -AssemblyName System.Speech
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
$synth.SelectVoice("Microsoft Zira Desktop")
$synth.SetOutputToWaveFile("d:\Projects\MAYA\tests\samples\en_sample_sapi.wav")
$synth.Speak("Hello Maya, can you help me plan my day today?")
$synth.Dispose()
Write-Output "English sample created successfully."
