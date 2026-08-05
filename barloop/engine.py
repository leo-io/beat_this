import os
import json
import numpy as np
import soundfile as sf

def apply_fade(audio_slice, sr, fade_ms=5):
    """Applies a 5ms equal-power micro fade-in/out to prevent clicks."""
    fade_len = int((fade_ms / 1000.0) * sr)
    if len(audio_slice) < fade_len * 2:
        fade_len = len(audio_slice) // 2
        
    if fade_len > 0:
        t = np.linspace(0, np.pi/2, fade_len)
        fade_in = np.sin(t)
        fade_out = np.cos(t)
        
        # Audio is shape (samples, channels)
        if audio_slice.ndim == 2:
            fade_in = fade_in[:, None]
            fade_out = fade_out[:, None]
            
        audio_slice[:fade_len] *= fade_in
        audio_slice[-fade_len:] *= fade_out
        
    return audio_slice

def parse_bars(events_list):
    """Groups indices into bars based on 'downbeat'. Discards pickup beats."""
    bars = []
    cur = []
    for i, ev in enumerate(events_list):
        if ev['type'] == 'downbeat':
            if cur:
                bars.append(cur)
            cur = [i]
        elif cur: # Only append if we've seen at least one downbeat
            cur.append(i)
    if cur:
        bars.append(cur)
    return bars

class MixSession:
    """Declarative MixSession Python API"""
    
    def __init__(self, sr=44100):
        self.sr = sr
        self.tracks = {} # track_id -> {'audio': ndarray, 'events': list, 'sr': int}
        self.lead_events = []
        self.layers = [] # list of layer specs
        
    def load_track(self, track_id, audio_path, json_path):
        """Loads normalized audio and JSON metadata for a track."""
        audio, sr = sf.read(audio_path)
        with open(json_path, 'r') as f:
            meta = json.load(f)
        self.tracks[track_id] = {
            'audio': audio,
            'events': meta['events'],
            'sr': sr
        }
        
    def set_lead(self, track_id, start_bar=1):
        """Sets the Lead track which defines the master timeline."""
        track = self.tracks[track_id]
        
        bars = parse_bars(track['events'])
        bar_idx = start_bar - 1
        if bar_idx < len(bars):
            src_start_idx = bars[bar_idx][0]
        else:
            src_start_idx = len(track['events'])
        
        # Grab all events starting from the specified bar
        events = track['events'][src_start_idx:]
        
        # Build timeline based on lead track
        current_time = 0.0
        self.lead_events = []
        for i, ev in enumerate(events):
            if i == 0:
                self.lead_events.append({'time': current_time, 'type': ev['type']})
            else:
                dt = ev['time'] - events[i-1]['time']
                current_time += dt
                self.lead_events.append({'time': current_time, 'type': ev['type']})
                
        # The lead track itself is rendered as a layer snapped to its own identical beats
        beats_count = len(self.lead_events)
        self.add_layer(track_id, start_bar=start_bar, beats=list(range(1, beats_count + 1)), gain_db=0.0)
        
    def add_layer(self, track_id, start_bar=1, beats=None, gain_db=0.0):
        """
        Adds a Background layer.
        start_bar: 1-indexed bar in the source track to start slicing from.
        beats: List of beat indices in the timeline to snap to (1-indexed).
        """
        track = self.tracks[track_id]
        
        lead_bars = parse_bars(self.lead_events)
        target_to_struct = {}
        for b_idx, bar in enumerate(lead_bars):
            for bt_idx, t_idx in enumerate(bar):
                target_to_struct[t_idx] = (b_idx, bt_idx)
                
        slave_bars = parse_bars(track['events'])
        slave_start_bar_idx = start_bar - 1
        
        if beats is None:
            beats = list(range(1, len(self.lead_events) + 1))
            
        src_indices = []
        target_beats_filtered = []
        for b in beats:
            t_idx = b - 1
            if t_idx not in target_to_struct:
                continue
            b_idx, bt_idx = target_to_struct[t_idx]
            
            s_bar_idx = slave_start_bar_idx + b_idx
            if s_bar_idx < len(slave_bars) and bt_idx < len(slave_bars[s_bar_idx]):
                src_indices.append(slave_bars[s_bar_idx][bt_idx])
                target_beats_filtered.append(b)
                
        gain_lin = 10 ** (gain_db / 20.0)
        
        layer = {
            'track_id': track_id,
            'src_indices': src_indices,
            'target_beats': target_beats_filtered,
            'gain': gain_lin
        }
        self.layers.append(layer)
        
    def render(self, output_path):
        """
        Slices arrays precisely with 5ms micro-fades, constructs the master timeline, 
        saves to a WAV file, and triggers playback.
        """
        if not self.lead_events:
            print("No lead track set.")
            return
            
        # Calculate total length (adding a 2 second tail just in case)
        total_len = int((self.lead_events[-1]['time'] + 2.0) * self.sr)
        master = np.zeros((total_len, 2))
        
        for layer in self.layers:
            track = self.tracks[layer['track_id']]
            src_events = track['events']
            src_audio = track['audio']
            if src_audio.ndim == 1:
                src_audio = np.stack([src_audio, src_audio], axis=-1)
                
            for i, target_b in enumerate(layer['target_beats']):
                target_idx = target_b - 1
                if target_idx >= len(self.lead_events) - 1:
                    continue # Skip if target beat is out of bounds
                    
                src_idx = layer['src_indices'][i]
                if src_idx >= len(src_events) - 1:
                    continue # Skip if source track ran out of beats
                    
                # Source slice boundaries
                s_time = src_events[src_idx]['time']
                e_time = src_events[src_idx + 1]['time']
                s_samp = int(s_time * self.sr)
                e_samp = int(e_time * self.sr)
                
                # Target slice insertion point
                t_time = self.lead_events[target_idx]['time']
                t_samp = int(t_time * self.sr)
                
                # Calculate master beat duration
                next_t_time = self.lead_events[target_idx + 1]['time']
                target_len_samp = int((next_t_time - t_time) * self.sr)
                
                # Truncate source slice if it's longer than master beat to prevent overlap
                if (e_samp - s_samp) > target_len_samp:
                    e_samp = s_samp + target_len_samp
                
                # Extract and apply micro-fade
                audio_slice = src_audio[s_samp:e_samp].copy()
                audio_slice = apply_fade(audio_slice, self.sr, fade_ms=5)
                audio_slice *= layer['gain']
                
                # Add to master
                end_samp = t_samp + len(audio_slice)
                if end_samp > total_len:
                    audio_slice = audio_slice[:total_len - t_samp]
                    end_samp = total_len
                    
                master[t_samp:end_samp] += audio_slice
                
        # Normalize to prevent clipping (simple peak normalization)
        max_val = np.max(np.abs(master))
        if max_val > 1.0:
            master /= max_val
            
        # Save to WAV
        sf.write(output_path, master, self.sr, subtype='PCM_16')
        print(f"Mix rendered to {output_path}")
        
        # Trigger immediate playback
        try:
            import simpleaudio as sa
            audio_16 = (master * 32767).astype(np.int16)
            play_obj = sa.play_buffer(audio_16, 2, 2, self.sr)
            print("Playback started... (non-blocking)")
        except ImportError:
            print("simpleaudio package not found, skipping immediate playback.")
