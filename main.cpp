//Main program
//User has to add photos (.png, .jpg) to /assets
//Program looks for them, saves the names in an array
//User chooses which to edit
//User chooses what effect to apply to the image
//Image gets saved in an 'assets/output/' folder
//User can choose to continue.
//Processing time is metered
//#define _CRT_SECURE_NO_WARNINGS
#include <CL/opencl.hpp>

#include <iostream>
#include <vector>
#include <chrono>
#include <random>
#include <filesystem>

#define STB_IMAGE_IMPLEMENTATION
#include "include/stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "include/stb_image_write.h"

#define ASSETS_FOLDER "assets/"
#define OUTPUT_FOLDER "assets/output/"

class Timer
{
    private:
    std::chrono::steady_clock::time_point start, end;
    public:
    Timer(){}
    void Start()
    {
        start = std::chrono::steady_clock::now();
    }
    void End()
    {
        end = std::chrono::steady_clock::now();
    }
    auto GetResult() //access with .count();
    {
        return std::chrono::duration_cast<std::chrono::milliseconds>(end-start);
    }
};

//OpenCL vvv
class DataSetup
{
    public:
    cl::Platform platform;
    cl::Device device;
    cl::Context context;
    cl::CommandQueue queue;
    cl::Program program;

    DataSetup(std::string kernelCode)
    {
        platform = cl::Platform::getDefault();
        device = cl::Device::getDefault();
        context = cl::Context(device);
        queue = cl::CommandQueue(context, device);

        program = cl::Program(context, kernelCode);
        program.build();
    }
};

std::string kernelCode = R"(
    __kernel void invert(__global unsigned char* inBuff, __global unsigned char* outBuff)
    {
        int idx = get_global_id(0);
        outBuff[idx] = 255 - inBuff[idx];
    }

    __kernel void verticalMirror(__global unsigned char* pixBuff, __global unsigned char* outBuff, int width, int height)
    {
        int row = get_global_id(0);
        int column = get_global_id(1);
        int mirroredColumn = width - 1 - column;
        for(int rgb = 0; rgb < 3; rgb++)
        {
            outBuff[(row * width + column) * 3 + rgb] = pixBuff[(row * width + mirroredColumn) * 3 + rgb];
        }
    }

    __kernel void sobel(__global unsigned char* inBuff, __global unsigned char* outBuff,
                        int width, int height)
    {
        int x = get_global_id(0);
        int y = get_global_id(1);

        if(x == 0 || x == width-1 || y == 0 || y == height-1)
        {
            outBuff[y * width + x] = 0;
            return;
        }

        float p00 = inBuff[(y-1) * width + (x-1)];
        float p01 = inBuff[(y-1) * width + x];
        float p02 = inBuff[(y-1) * width + (x+1)];

        float p10 = inBuff[y * width + (x-1)];
        float p11 = inBuff[y * width + x];
        float p12 = inBuff[y * width + (x+1)];

        float p20 = inBuff[(y+1) * width + (x-1)];
        float p21 = inBuff[(y+1) * width + x];
        float p22 = inBuff[(y+1) * width + (x+1)];

        float surrPix[9] = {p00, p01, p02, p10, p11, p12, p20, p21, p22};

        float Gx[9] = {-1.0, 0, 1.0, -2.0, 0, 2.0, -1.0, 0, 1.0};
        float Gy[9] = {-1.0, -2.0, -1.0, 0, 0, 0, 1.0, 2.0, 1.0};

        float sumGx = 0, sumGy = 0;
        for(int i = 0; i < 9; i++)
        {
            Gx[i] = Gx[i] * surrPix[i];
            Gy[i] = Gy[i] * surrPix[i];

            sumGx += Gx[i];
            sumGy += Gy[i];
        }

        float mag = sqrt(sumGx * sumGx + sumGy * sumGy);
        outBuff[y * width + x] = (unsigned char)(mag > 255 ? 255 : mag);
    }
)";

class ImageProcessor
{
    private:
    std::string imagePath;
    std::string imageName;
    std::string outputPath;
    int width, height, channels;
    unsigned char* inPixels;
    unsigned char* outPixels;
    cl::Buffer inBuff;
    cl::Buffer outBuff;
    cl::Kernel kernel;
    DataSetup data;
    Timer timer;

    public:
    ImageProcessor(DataSetup& data, std::string imagePath): data(data), imagePath(imagePath)
    {
       size_t pos = imagePath.find_last_of('/');
       imageName = imagePath.substr(pos + 1);
    }
    //we'll need different number of channels, for this reason we can't just load the pixels & buffers inside the constructor

    void InvertColors()
    {
        inPixels = stbi_load(imagePath.c_str(), &width, &height, &channels, 3);

        timer.Start();

        inBuff = cl::Buffer(data.context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(unsigned char) * width * height * channels, inPixels);
        outBuff = cl::Buffer(data.context, CL_MEM_WRITE_ONLY, sizeof(unsigned char) * width * height * channels);

        kernel = cl::Kernel(data.program, "invert");
        kernel.setArg(0, inBuff);
        kernel.setArg(1, outBuff);

        outPixels = (unsigned char*)malloc(sizeof(unsigned char) * width * height * channels);
        data.queue.enqueueNDRangeKernel(kernel, cl::NullRange, cl::NDRange(width * height * channels));
        data.queue.enqueueReadBuffer(outBuff, CL_TRUE, 0, sizeof(unsigned char) * width * height * channels, outPixels);
        data.queue.finish();

        timer.End();

        outputPath = (OUTPUT_FOLDER + std::string("Inverted_") + imageName);
        stbi_write_png(outputPath.c_str(), width, height, channels, outPixels, width*channels);
        std::cout << "Done!\n"
            <<"- Image saved in '" << outputPath << "\'\n"
            <<"- Processing time: " << timer.GetResult().count() << " milliseconds\n";

        stbi_image_free(inPixels);
        free(outPixels);
    }

    void VerticalMirror()
    {
        inPixels = stbi_load(imagePath.c_str(), &width, &height, &channels, 3);

        timer.Start();

        inBuff = cl::Buffer(data.context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(unsigned char) * width * height * channels, inPixels);
        outBuff = cl::Buffer(data.context, CL_MEM_WRITE_ONLY, sizeof(unsigned char) * width * height * channels);

        kernel = cl::Kernel(data.program, "verticalMirror");
        kernel.setArg(0, inBuff);
        kernel.setArg(1, outBuff);
        kernel.setArg(2, width);
        kernel.setArg(3, height);

        outPixels = (unsigned char *)malloc(sizeof(unsigned char) * width * height * channels);
        data.queue.enqueueNDRangeKernel(kernel, cl::NullRange, cl::NDRange(width, height));
        data.queue.enqueueReadBuffer(outBuff, CL_TRUE, 0, sizeof(unsigned char) * width * height * channels, outPixels);
        data.queue.finish();

        timer.End();

        outputPath = (OUTPUT_FOLDER + std::string("vMirrored_") + imageName);
        stbi_write_png(outputPath.c_str(), width, height, channels, outPixels, width * channels);
        std::cout << "Done!\n"
                  << "- Image saved in '" << outputPath << "\'\n"
                  << "- Processing time: " << timer.GetResult().count() << " milliseconds\n";

        stbi_image_free(inPixels);
        free(outPixels);
    }

    void HighlightEdges()
    {
        inPixels = stbi_load(imagePath.c_str(), &width, &height, &channels, 1); //grayscale

        timer.Start();

        inBuff = cl::Buffer(data.context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(unsigned char) * width * height, inPixels);
        outBuff = cl::Buffer(data.context, CL_MEM_WRITE_ONLY, sizeof(unsigned char) * width * height);

        kernel = cl::Kernel(data.program, "sobel");
        kernel.setArg(0, inBuff);
        kernel.setArg(1, outBuff);
        kernel.setArg(2, width);
        kernel.setArg(3, height);

        outPixels = (unsigned char *)malloc(sizeof(unsigned char) * width * height);
        data.queue.enqueueNDRangeKernel(kernel, cl::NullRange, cl::NDRange(width, height));
        data.queue.enqueueReadBuffer(outBuff, CL_TRUE, 0, sizeof(unsigned char) * width * height, outPixels);
        data.queue.finish();

        timer.End();

        outputPath = (OUTPUT_FOLDER + std::string("Sobel_") + imageName);
        stbi_write_png(outputPath.c_str(), width, height, 1, outPixels, width);
        std::cout << "Done!\n"
                  << "- Image saved in '" << outputPath << "\'\n"
                  << "- Processing time: " << timer.GetResult().count() << " milliseconds\n";

        stbi_image_free(inPixels);
        free(outPixels);
    }
};

//OpenCL ^^^

void loadImageNames(std::vector<std::string> &names)
{
    names.clear();
    std::string extensions[] = {".png", ".jpg"};
    for(const auto & entry : std::filesystem::directory_iterator(ASSETS_FOLDER))
    {
        if(entry.path().has_extension())
        {
            for(int i = 0; i < std::size(extensions); i++)
            {
                if(entry.path().extension() == extensions[i])
                    names.emplace_back(entry.path().string());
            }
        }
    }
}

void showLoadedImageNames(std::vector<std::string> &names)
{
    if(names.size() == 0)
    {
        std::cout << "No images available!\nTry adding images to " << ASSETS_FOLDER << " (.png / .jpg)\n";
        return;
    }
    std::cout << "\n- Available images:\n";
    int idx = 0;
    for(const std::string &n : names)
    {
        std::cout << idx++ << ". " << n << '\n';
    }
}

void HelloMessage()
{
    std::cout << "\n>> Welcome to the *Terminal OpenCL Image Processor* ! <<\n"
        << "- Add images to the '" << ASSETS_FOLDER << "' folder and select 'Reload images' to have access to them."; 
}

void InputIcon()
{
    std::cout << "\n>_: ";
}

int MainMenu()
{
    std::cout << "\n- Choose an action:\n";
    std::cout << "0. Exit\n"
        << "1. Reload images\n"
        << "2. Choose an image\n";
    int choice;
    InputIcon();
    while (!(std::cin >> choice) || choice < 0 || choice > 2)
    {
        std::cout << "Invalid option! Try again!\n";
        std::cin.clear();
        std::cin.ignore(255, '\n');
        InputIcon();
    }
    return choice;
}

int ChooseImage(std::vector<std::string> &names)
{
    if(names.size() == 0)
    {
        std::cout << "Oops! No files to chose from!\nTry adding images to " << ASSETS_FOLDER << " (.png / .jpg)\n";
        return -1;
    }
    std::cout << "\n- Choose an image (index) to process:";
    showLoadedImageNames(names);
    int choice;
    InputIcon();
    while(!(std::cin >> choice) || choice < 0 || choice > names.size() - 1)
    {
        std::cout << "Invalid option! Try again!\n";
        std::cin.clear();
        std::cin.ignore(255, '\n');
        InputIcon();
    }
    return choice;
}

int ChooseEffect(std::string imagePath)
{
    std::cout << "\n- Choose the effect to apply to '" << imagePath << "':\n"
        << "0. Cancel\n"
        << "1. Invert colors\n"
        << "2. Vertical mirror\n"
        << "3. Highlight edges\n";
    int choice;
    InputIcon();
    while(!(std::cin >> choice) || choice < 0 || choice > 3)
    {
        std::cout << "Invalid option! Try again!\n";
        std::cin.clear();
        std::cin.ignore(255, '\n');
        InputIcon();
    }
    return choice;
}

int main()
{
    DataSetup data(kernelCode);
    std::vector<std::string> fileNames;
    loadImageNames(fileNames);
    bool running = true;

    HelloMessage();

    while(running)
    {  
        int menu = MainMenu();
        switch(menu)
        {
            case 0:
            {
                running = false;
                std::cout << "Exiting program...\n";
                continue;
                break;
            }
            case 1:
            {
                loadImageNames(fileNames);
                std::cout << "Reloaded images!";
                showLoadedImageNames(fileNames);
                break;
            }
            case 2:
            {
                int imageIdx = ChooseImage(fileNames);
                if(imageIdx == -1) break; //shouldn't even be able to get here
                std::string imagePath = fileNames[imageIdx]; // we'll just copy, avoids overcomplications
                int effect = ChooseEffect(imagePath);
                if(effect)
                {
                    std::cout << "\nPreparing resources...\n";
                }
                ImageProcessor imageProc(data, imagePath);

                switch (effect)
                {
                    case 0:
                    {
                        std::cout << "Process canceled!\n";
                        break;
                    }
                    case 1:
                    {
                        std::cout << "Inverting colors...\n";
                        imageProc.InvertColors();
                        break;
                    }
                    case 2:
                    {
                        std::cout << "Mirroring vertically...\n";
                        imageProc.VerticalMirror();
                        break;
                    }
                    case 3:
                    {
                        std::cout << "Highlighting edges...\n";
                        imageProc.HighlightEdges();
                        break;
                    }
                    default:
                    {
                        std::cout << "Something went wrong...\n";
                        break;
                    }
                }
                break;
            }
            default:
            {
                std::cout << "Something went wrong...\n";
                break;
            }
        }
    }
    return 0;
}