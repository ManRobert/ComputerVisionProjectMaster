# Ejection fraction from heart ultrasound

This is my final project for the Computer Vision course. It takes an ultrasound video of the heart and works out the ejection fraction, the share of blood the left ventricle pushes out with each beat. In the clinic someone still has to trace the ventricle, by hand or with semi-automatic tools, on the frames where the heart is fullest and emptiest. It takes time, and in the study that published the dataset, cardiologists measuring the same patients differed by 8 to 13 points on average.

## How it works

I trained a U-Net from scratch to find the left ventricle in every frame. Everything after that is done with classic methods:

- the mask is cleaned with a morphological opening, then I keep the largest connected component and fill its holes;
- image moments give the center and the long axis of the ventricle;
- the ventricle is cut into 20 discs across that axis, and Simpson's biplane method turns them into a volume using the two-chamber and the four-chamber view together;
- a Fourier low-pass filter smooths the volume curve, so the program finds the full heart (end-diastole) and the empty heart (end-systole) by itself.

## Results

I tested it on the 50 test patients of the official split, which the network never saw during training. The network's contour overlaps the cardiologist's with a Dice of 0.95 on the full heart and 0.93 on the empty heart, and my ejection fraction is 3.8 points away from the cardiologist's on average. It isn't perfect: for 3 of the 50 patients the difference is more than 10 points. All the numbers are in results.txt.

## Running it

```
pip install -r requirements.txt
python main.py 27
python evaluate.py
```

main.py opens the interactive demo for one test patient (27 here). evaluate.py runs the whole test again and rewrites results.txt. The trained network is already in models/unet.pt.

## Data

The data is not in this repository because it's almost 4 GB. I used the CAMUS dataset, which you can download here:

https://humanheart-project.creatis.insa-lyon.fr/database/#collection/6373703d73e9f0047faa1bc8

