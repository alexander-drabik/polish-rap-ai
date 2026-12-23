from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import lyricsgenius
from lyricsgenius import Genius
from requests import HTTPError


def fetch_artist_list(path: Path) -> list[str]:
    return path.read_text().splitlines()

def download_artist_data(genius: Genius, artist_name: str) -> bool:
    filename = f"data/lyrics/{artist_name.replace(' ', '_')}.json"
    if Path(filename).exists():
        print(f"Skipping {artist_name} - already exists")
        return False

    print(f"Artist Search: {artist_name}")
    try:
        artist = genius.search_artist(
            artist_name, max_songs=None, include_features=False, sort="popularity"
        )
        if not artist:
            print(f"Could not find: {artist_name}")
            return False

        print(f"Artist Found: {artist.name}")
        print(f"Found: {len(artist.songs)} songs")

        artist.to_json(filename)
    except HTTPError as e:
        print(e)
    return True

def main():
    with open("data/token.txt", "r") as f:
        token = f.read().strip()

    genius = lyricsgenius.Genius(token)

    genius.timeout = 20
    genius.retries = 5

    artist_names = fetch_artist_list(Path("data/artist_list.txt"))
    with ThreadPoolExecutor(max_workers=2) as executor:
        executor.map(lambda artist_name: download_artist_data(genius, artist_name), artist_names)
