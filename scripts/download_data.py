"""Download RAVDESS and CREMA-D datasets."""

import os
import sys
import zipfile
import tarfile
import subprocess
from pathlib import Path

import requests
from tqdm import tqdm


def download_file(url: str, dest: Path, desc: str = "Downloading"):
    """Download a file with progress bar."""
    if dest.exists():
        print(f"  Already exists: {dest}")
        return

    dest.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(url, stream=True)
    response.raise_for_status()
    total = int(response.headers.get("content-length", 0))

    with open(dest, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=desc) as pbar:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)
            pbar.update(len(chunk))


def download_ravdess(data_dir: Path):
    """Download RAVDESS speech audio from Zenodo."""
    ravdess_dir = data_dir / "ravdess"
    ravdess_dir.mkdir(parents=True, exist_ok=True)

    # Check if already downloaded
    existing_wavs = list(ravdess_dir.rglob("*.wav"))
    if len(existing_wavs) > 1000:
        print(f"RAVDESS already downloaded: {len(existing_wavs)} files")
        return

    # RAVDESS Speech audio files from Zenodo
    # Each actor is a separate zip
    base_url = "https://zenodo.org/records/1188976/files"

    for actor_id in range(1, 25):
        actor_name = f"Audio_Speech_Actors_01-24.zip"
        zip_path = data_dir / actor_name

        if not zip_path.exists() and not (ravdess_dir / f"Actor_{actor_id:02d}").exists():
            # Download the full speech zip (all actors in one file)
            url = f"{base_url}/{actor_name}?download=1"
            print(f"Downloading RAVDESS speech audio...")
            download_file(url, zip_path, "RAVDESS Speech")
            break  # Only need to download once

    # Extract
    zip_path = data_dir / "Audio_Speech_Actors_01-24.zip"
    if zip_path.exists():
        print("Extracting RAVDESS...")
        with zipfile.ZipFile(zip_path, "r") as z:
            z.extractall(data_dir / "ravdess_temp")

        # Move files to ravdess dir
        temp_dir = data_dir / "ravdess_temp"
        for actor_dir in sorted(temp_dir.rglob("Actor_*")):
            if actor_dir.is_dir():
                target = ravdess_dir / actor_dir.name
                if not target.exists():
                    actor_dir.rename(target)

        # Cleanup
        import shutil
        if temp_dir.exists():
            shutil.rmtree(temp_dir)
        zip_path.unlink(missing_ok=True)

    # Also download Song audio for more data
    song_name = "Audio_Song_Actors_01-24.zip"
    song_zip = data_dir / song_name
    if not song_zip.exists():
        url = f"{base_url}/{song_name}?download=1"
        print("Downloading RAVDESS song audio...")
        try:
            download_file(url, song_zip, "RAVDESS Song")
        except Exception as e:
            print(f"  Song download failed (optional): {e}")

    if song_zip.exists():
        print("Extracting RAVDESS song...")
        with zipfile.ZipFile(song_zip, "r") as z:
            z.extractall(data_dir / "ravdess_song_temp")

        temp_dir = data_dir / "ravdess_song_temp"
        for actor_dir in sorted(temp_dir.rglob("Actor_*")):
            if actor_dir.is_dir():
                target = ravdess_dir / actor_dir.name
                target.mkdir(exist_ok=True)
                for wav in actor_dir.glob("*.wav"):
                    dest = target / wav.name
                    if not dest.exists():
                        wav.rename(dest)

        import shutil
        if temp_dir.exists():
            shutil.rmtree(temp_dir)
        song_zip.unlink(missing_ok=True)

    final_count = len(list(ravdess_dir.rglob("*.wav")))
    print(f"RAVDESS: {final_count} audio files ready")


def download_cremad(data_dir: Path):
    """Download CREMA-D dataset from GitHub."""
    cremad_dir = data_dir / "crema-d"
    cremad_dir.mkdir(parents=True, exist_ok=True)

    existing_wavs = list(cremad_dir.rglob("*.wav"))
    if len(existing_wavs) > 5000:
        print(f"CREMA-D already downloaded: {len(existing_wavs)} files")
        return

    # CREMA-D audio files are hosted on GitHub
    # Clone the AudioWAV directory
    clone_dir = data_dir / "CREMA-D-clone"

    if not clone_dir.exists():
        print("Cloning CREMA-D repository (audio files only)...")
        subprocess.run(
            [
                "git", "clone", "--depth", "1", "--filter=blob:none", "--sparse",
                "https://github.com/CheyneyComputerScience/CREMA-D.git",
                str(clone_dir),
            ],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(clone_dir), "sparse-checkout", "set", "AudioWAV"],
            check=True,
        )

    # Move wav files
    audio_dir = clone_dir / "AudioWAV"
    if audio_dir.exists():
        print("Moving CREMA-D audio files...")
        for wav in tqdm(list(audio_dir.glob("*.wav")), desc="CREMA-D files"):
            dest = cremad_dir / wav.name
            if not dest.exists():
                import shutil
                shutil.copy2(wav, dest)

    # Cleanup clone
    import shutil
    if clone_dir.exists():
        shutil.rmtree(clone_dir)

    final_count = len(list(cremad_dir.glob("*.wav")))
    print(f"CREMA-D: {final_count} audio files ready")


def main():
    project_root = Path(__file__).parent.parent
    data_dir = project_root / "data"
    data_dir.mkdir(exist_ok=True)

    print("=" * 60)
    print("Downloading Speech Emotion Recognition Datasets")
    print("=" * 60)

    print("\n[1/2] RAVDESS...")
    download_ravdess(data_dir)

    print("\n[2/2] CREMA-D...")
    download_cremad(data_dir)

    print("\nAll datasets ready!")


if __name__ == "__main__":
    main()
