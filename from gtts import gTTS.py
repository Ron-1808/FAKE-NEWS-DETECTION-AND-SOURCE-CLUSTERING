from gtts import gTTS

lyrics = """
From the silence rises a name...
A force of dharma, a sacred flame...
When darkness falls and hope seems gone...
The world awakens to Ram...

Born with truth in every breath,
Fearless eyes that challenge death,
Through the fire, through the pain,
Echoing the name of Ram!

Jai Shri Ram! Hear the call!
Rise above, stand tall!
When the world begins to fall,
Ram will conquer all!

Bow of courage, heart so pure,
A king whose truth will endure,
Chains will break, fear will fade,
Ram is here, the world will change!

Jai Shri Ram! Jai Shri Ram!
Let it echo, let it storm!
In every heart, in every land—
Forever rises Ram!
"""

tts = gTTS(text=lyrics, lang='en')
tts.save("ram_power_song.mp3")

print("Audio generated: ram_power_song.mp3")