from barloop.engine import MixSession

def main():
    mix = MixSession()

    audio_b = "barloop/processed_audio/backfired.wav"
    json_b = "barloop/metadata/backfired.json"
    
    audio_m = "barloop/processed_audio/marea.wav"
    json_m = "barloop/metadata/marea.json"
    
    print("Loading tracks...")
    mix.load_track("backfired", audio_b, json_b)
    mix.load_track("marea", audio_m, json_m)
    
    print("Setting Lead track (marea) starting at its bar 1...")
    mix.set_lead("marea", start_bar=1)
    
    print("Adding background track (backfired) starting at its bar 17, snapping to the first 64 beats of the lead...")
    mix.add_layer("backfired", start_bar=17, beats=list(range(1, 65)), gain_db=-2.0)
    
    out_path = "barloop/rendered_mix.wav"
    mix.render(out_path)

if __name__ == "__main__":
    main()
