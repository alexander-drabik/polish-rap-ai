import lyricsgenius
import sys

def main():
    with open("data/token.txt", "r") as f:
        token = f.read().strip()
    genius = lyricsgenius.Genius(token)

    genius.remove_section_headers = True 
    genius.timeout = 20
    genius.retries = 5

    for artist_name in sys.argv[1:]:
        try:
            filename = f"data/lyrics/Teksty_{artist_name.replace(' ', '_')}.txt"

            print(f"Artist Search: {artist_name}")
            
            artist = genius.search_artist(artist_name, max_songs=None, include_features=False, sort="popularity")

            if artist:
                print(f"Artist Found: {artist.name}")
                print(f"Found: {len(artist.songs)} songs")

                with open(filename, 'w', encoding='utf-8') as f:
                    
                    for i, song in enumerate(artist.songs):
                        if song and song.lyrics:
                            print (song.primary_artist)
                            print(f"\t> Saving [{i+1}/{len(artist.songs)}]: {song.title}")
                            
                            f.write(f"--- {song.title} ---\n\n")
                            f.write(song.lyrics)
                            f.write("\n\n" + "="*40 + "\n\n")
                        else:
                            print(f"\t> Skipping (no lyrics): {song.title}")

                print(f"\n Saved {artist_name} lyrics to file: {filename}")

            else:
                print(f"Nie znaleziono artysty o nazwie: {artist_name}")

        except Exception as e:
            print(e.with_traceback)
