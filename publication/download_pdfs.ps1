# download_pdfs.ps1 - download the free PDFs listed in readme.md into .\pdf\
# Run:  powershell -ExecutionPolicy Bypass -File .\download_pdfs.ps1
# Files already present are skipped. A download that does not return a PDF is
# deleted and reported, so you can open that link in a browser instead.

$ErrorActionPreference = "Stop"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$out  = Join-Path $here "pdf"
New-Item -ItemType Directory -Force -Path $out | Out-Null
$ua = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"

$papers = @(
  @{ f = "Intaratep_2016_quadcopter_static_thrust_AIAA.pdf";      u = "https://www.bu.edu/ufmal/files/2016/07/aiaa-2016-2873.pdf" },
  @{ f = "Alkmim_2022_drone_noise_directivity_JASA.pdf";           u = "https://lirias.kuleuven.be/retrieve/684819" },
  @{ f = "YupaVillanueva_2024_psychoacoustic_flyover_AIAA.pdf";    u = "https://repository.tudelft.nl/file/File_fd8ff51b-a695-4ee7-9b49-11ee87791313" },
  @{ f = "Baars_2021_rotor_modulation_bispectral_AIAA.pdf";        u = "https://pure.tudelft.nl/ws/portalfiles/portal/86910795/6.2021_0713.pdf" },
  @{ f = "Preprint_2026_reduced_order_UAV_acoustic_signature.pdf"; u = "https://www.preprints.org/frontend/manuscript/3ddb982fc53d8e6fae2e1fd69f4d8fea/download_pub" },
  @{ f = "Jeon_2017_drone_sound_detection_EUSIPCO.pdf";            u = "https://new.eurasip.org/Proceedings/Eusipco/Eusipco2017/papers/1570337347.pdf" },
  @{ f = "AlEmadi_2021_drone_detection_GAN_Sensors.pdf";           u = "https://www.mdpi.com/1424-8220/21/15/4953/pdf" },
  @{ f = "Casabianca_2021_late_fusion_UAV_detection_Drones.pdf";   u = "https://www.mdpi.com/2504-446X/5/3/54/pdf" },
  @{ f = "Marcoux_2026_drone_package_delivery_arXiv.pdf";          u = "https://arxiv.org/pdf/2602.09991" },
  @{ f = "Shulman_2026_EchoHawk_arXiv.pdf";                        u = "https://arxiv.org/pdf/2606.29589" },
  @{ f = "Vilhurin_2026_battlefield_UAV_detection_arXiv.pdf";      u = "https://arxiv.org/pdf/2608.14287" },
  @{ f = "Wang_2025_multiclass_drone_dataset_arXiv.pdf";           u = "https://arxiv.org/pdf/2509.04715" },
  @{ f = "Gupta_2025_DroneAudioset_NeurIPS.pdf";                   u = "https://arxiv.org/pdf/2510.15383" },
  @{ f = "Seidaliyeva_2023_drone_detection_review_Sensors.pdf";    u = "https://www.mdpi.com/1424-8220/24/1/125/pdf" },
  @{ f = "Rahman_2024_UAV_detection_ML_survey_RemoteSensing.pdf";  u = "https://www.mdpi.com/2072-4292/16/5/879/pdf" },
  @{ f = "Samaras_2019_counter_UAV_deep_learning_Sensors.pdf";     u = "https://www.mdpi.com/1424-8220/19/22/4837/pdf" }
)

$ok = 0; $failed = @()
foreach ($p in $papers) {
  $dest = Join-Path $out $p.f
  if (Test-Path $dest) { Write-Host "skip  $($p.f) (already there)"; $ok++; continue }
  try {
    Invoke-WebRequest -Uri $p.u -OutFile $dest -UserAgent $ua -MaximumRedirection 10 -UseBasicParsing
    $head = [System.IO.File]::ReadAllBytes($dest)[0..3]
    if ([System.Text.Encoding]::ASCII.GetString($head) -ne "%PDF") { throw "not a PDF (probably a web page or a block)" }
    Write-Host "ok    $($p.f)"; $ok++
  } catch {
    if (Test-Path $dest) { Remove-Item $dest -Force }
    Write-Host "FAIL  $($p.f): $($_.Exception.Message)" -ForegroundColor Yellow
    $failed += $p
  }
  Start-Sleep -Milliseconds 800
}

Write-Host ""
Write-Host "$ok of $($papers.Count) PDFs in $out"
if ($failed.Count) {
  Write-Host "Open these in a browser and save them into pdf\ with the name shown:"
  foreach ($p in $failed) { Write-Host "  $($p.f)  <-  $($p.u)" }
}
Write-Host "No free copy: Ko et al. 2023 (doi 10.1121/10.0022352), Sedunov et al. 2019 (doi 10.1109/HST47167.2019.9032916)."
