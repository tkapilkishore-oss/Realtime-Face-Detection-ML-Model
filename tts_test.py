import pyttsx3

print("Starting isolated TTS test...")

try:
    # Initialize the engine
    engine = pyttsx3.init('sapi5')
    
    # List available voices
    voices = engine.getProperty('voices')
    print(f"Found {len(voices)} voices on your system:")
    for i, voice in enumerate(voices):
        print(f"  [{i}] {voice.name} - ID: {voice.id}")
    
    # Speak a test message
    engine.say("Hello, this is a test of the speech engine.")
    print("Attempting to speak. Check your speaker volume and Windows Volume Mixer.")
    engine.runAndWait()
    
    # Try the first voice if one exists
    if voices:
        engine.setProperty('voice', voices[0].id)
        engine.say("Test complete using the first voice.")
        engine.runAndWait()

except Exception as e:
    print(f"\nFATAL ERROR: pyttsx3 failed to initialize or run: {e}")
    print("This confirms a system-level issue with your TTS service (SAPI) or missing audio drivers.")

print("TTS test script finished.")
