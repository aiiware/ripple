# Ripple

Two black holes collided and left nothing to see. Can you hear them?

This is a sample project by Aii, made for our demo video. In the video, a student called Maya looks for the sound of two black holes in an hour of noise, so her class can hear it on Space Day. Maya is not a real person. Aii CLI wrote `search.py` and `match.py`.

**The recordings are simulated.** A small script computes them. Nothing comes from a real detector.

## Try it

You need Python 3.10 or later, about 350 MB of free space and about four minutes. We tested it with NumPy 1.26, SciPy 1.15 and Matplotlib 3.10.

1. Install the packages: `pip install numpy scipy matplotlib`
2. Download `make_hour.py` from the [release](https://github.com/aiiware/ripple/releases) into this folder, and make the two recordings: `python3 make_hour.py .`
3. Search each recording:

   ```sh
   python3 search.py bank
   python3 search.py washington
   python3 search.py louisiana
   ```

4. Compare the two places: `python3 match.py`
5. Check the answer: `python3 check.py`

`make_hour.py` is not in this folder because it gives the answer away: it says where the ripple is hidden.

## What is here

- `search.py` looks for the signal in one recording at a time
- `match.py` compares the two places, and writes the answer, the pictures and `sound.wav`
- `check.py` checks the answer
- `results.txt` is what the programs printed for us
- `answer.json` is the moment of the ripple at each place, in seconds

## What we found

The two places are 3,000 km apart: Washington state and Louisiana. Both heard the ripple about 1,760 seconds in, 7.3 milliseconds apart. Three other moments were louder, but each was loud in only one place.

## License

[MIT](LICENSE)
