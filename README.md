# Terminal OpenCL Image Processor

## A GPU accelerated image processor straight from the terminal, can invert colors, mirror and apply Sobel edge detection on any image inside 'assets/' folder

#### Requirements: CMake, OpenCL SDK, vcpkg

## Build:
```bash
mkdir build
cd build
cmake .. -DCMAKE_TOOLCHAIN_FILE=C:/vcpkg/scripts/buildsystems/vcpkg.cmake
cmake --build .
```

## Run:
```bash
./Debug/main.exe
```

### Example:
```
>> Welcome to the *Terminal OpenCL Image Processor* ! <<
- Add images to the 'assets/' folder and select 'Reload images' to have access to them.
- Choose an action:
0. Exit
1. Reload images
2. Choose an image

>_: 2

- Choose an image (index) to process:
- Available images:
0. assets/OpenCL_image.png

>_: 0

- Choose the effect to apply to 'assets/OpenCL_image.png':
0. Cancel
1. Invert colors
2. Vertical mirror
3. Highlight edges

>_: 1
Preparing resources...
Inverting colors...
Done!
- Image saved in 'assets/output/Inverted_OpenCL_image.png'
- Processing time: 8 milliseconds
```

![Before](assets/OpenCL_logo.png)
![After](assets/examples/Inverted_OpenCL_logo.png)