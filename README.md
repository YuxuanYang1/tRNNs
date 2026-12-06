# tRNNs
原名JYPProgram_Simulated-neural-network。<br/>
一些模拟神经网络。<br/>
库依赖：`numpy` `pyqt5` `matplotlib`<br/>
formerly JYPProgram_Simulated-neural-network.<br/>
Some simulated neural networks. <br/> 
Library dependency: `numpy` `pyqt5` `matplotlib`<br/>

## 0.介绍 introduce
这个项目主体由`python3.8`写成，使用`numpy`完成模拟神经网络部分，使用`matplotlib`完成绘图部分，使用`pyqt5`完成gui部分（这也是我们没有使用`Nuitka`的原因）。<br/>
它是作为一群高中生的研究性学习工具诞生的，所以不尽完善，敬请指教。<br/>
项目结束后，或将停止更新，不过欢迎fork。<br/>
The main body of this project is written in `python3.8`, using `numpy` to complete the simulated neural network part, `matplotlib` to complete the drawing part, and `pyqt5` to complete the gui part (this is why we did not use `Nuitka`). <br/> 
It was born as a research study tool for a group of high school students, so it is not perfect, so please give me your advice. <br/>
Updates may stop after the project ends, but forks are welcome. <br/>

## 1.开启 start
1.直接使用源代码 directly use python source <br/>
向终端输入: Enter into the terminal: <br/>
```bash
python main.py
```
`python`可根据情况改为`python3`/`python3.14`等。<br/>
`python` can be changed to `python3`/`python3.14`, etc. according to the situation.<br/>
2.使用`release`中的打包文件 Use package files in `release`<br/>
下载对应压缩包后解压压缩包中的全部文件。<br/>
由于使用`pyinstaller`打包，可能会有误报毒的情况发生。<br/>
After downloading Corresponding compressed package, decompress all the files in the compressed package. <br/>
Since `pyinstaller` is used for packaging, false positives may occur.<br/>

## 2.使用 use
按照提示使用即可。注意：`json`文件不能直接读取，需要使用应用内转换工具转为`txt`文件<br/>
Just follow the instructions and use it. Note: `json` files cannot be read directly and need to be converted to `txt` files using the in-app conversion tool<br/>
我们使用`npz`文件对模型与训练记录进行存储。<br/>
We use `npz` files to store models and training records. <br/>
目前Qt内文字仍为中文，没有英文翻译。<br/>
At present, the text in Qt is still in Chinese and there is no English translation. <br/>

## 3.更新历史 update history
```
- v0.0(Stable) 基础矩阵版本。
- v0.1(Stable) 丰富形成三大模型，编制numpy版本。
- v0.2.0-Alpha(Unstable) 首次开发图形化版本，接入三个主要模型, 置于visual文件夹。 主要用于基础研究，为测试版本，可能有少许漏洞。
- v0.2.0-Beta(Unstable) 这个版本有所改进，存于root文件夹中。 新引入了文件夹功能，txt准备，RNN计分功能。 主要用于基础研究，为测试版本，可能有少许漏洞。
- v0.2.1.Stable(0） 这是图形化版本的最新稳定版本。 修复了一些已知问题。
- v0.2.1.Stable(0p) 完善了.github的workflow部分，完成应用打包。
```
``` 
- v0.0(Stable) Basic matrix version.
- v0.1 (Stable) enriches the three major models and compiles the numpy version.
- v0.2.0-Alpha(Unstable) The graphical version is developed for the first time, connected to three main models, and placed in the visual folder. It is mainly used for basic research. It is a test version and may have some bugs.
- v0.2.0-Beta(Unstable) This version has been improved and is stored in the root folder. Newly introduced folder function, txt preparation, RNN scoring function. It is mainly used for basic research. It is a test version and may have some bugs.
- v0.2.1.Stable(0) This is the latest stable version of the graphical version. Fixed some known issues.
- v0.2.1.Stable(0p) improves the workflow part of .github and completes application packaging.
```
---
(*YuxuanYang1*,2026.11.28)
