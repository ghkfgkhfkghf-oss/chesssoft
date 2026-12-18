# Chess Study Analyzer — image recognition + Stockfish

Android 14 / API 34. Imports a board image, runs on-device piece-position recognition with ONNX Runtime, converts the 64-square output to FEN, and lets the user verify/edit the result before Stockfish analysis.

## Required recognition model

Download `chessquerieslite-vits-644-int8.onnx` from the model link documented in the ChessRec Android project and put it at:

`app/src/main/assets/models/chessquerieslite-vits-644-int8.onnx`

Source and model details: https://github.com/khued200/ChessRec-Lightweight-Chess-Board-Recognition-for-Android

**License restriction:** the model is PolyForm Noncommercial 1.0.0. This integration is suitable for personal/non-commercial use only unless you obtain separate rights. The model predicts piece placement only; side to move, castling rights and en-passant are initialized to `w KQkq - 0 1` and should be corrected by the user where needed.

## Recognition behavior

- Select a screenshot/image from device storage.
- Tap **Recognize pieces from image**.
- The model resizes the full image to 644×644 and predicts 64 squares in a8-to-h1 order.
- Mean confidence below 0.50 is rejected; otherwise a FEN is placed into the editable field.
- Always verify the board orientation and every piece before analysis. Clear, straight-on 2D board screenshots work best. This is not a robust detector for arbitrary camera angles or boards occupying only a small part of an image.

## Build APK

Push to GitHub and run Actions → **Build Android APK with Stockfish**. Download the `checkmate-analyzer-stockfish-debug` artifact. Add the ONNX model asset above before building if you want recognition to work; the project does not redistribute the non-commercial model weights.

Stockfish is GPLv3; include corresponding source and license when redistributing the engine binary.
