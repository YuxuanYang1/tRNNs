# tRNNs
原名JYPProgram_Simulated-neural-network。<br/>
一些模拟神经网络。<br/>
库依赖：`numpy` `pyqt5` `matplotlib`<br/>
formerly JYPProgram_Simulated-neural-network.<br/>
Some simulated neural networks. <br/> 
Library dependency: `numpy` `pyqt5` `matplotlib`<br/>

## 0.介绍 introduce
这个项目主体由`python3.8`写成，使用`numpy`完成模拟神经网络部分，使用`matplotlib`完成绘图部分，
使用`pyqt5`完成gui部分（这也是我们没有使用`Nuitka`进行打包的原因）。<br/>
它是作为一群高中生的研究性学习工具诞生的，所以不尽完善，敬请指教。<br/>
项目结束后，或将停止更新，不过欢迎fork，只要你不是用于商业用途。<br/>
目前整体仍由中文写成。<br/>
The main body of this project is written in `python3.8`,
using `numpy` to complete the simulated neural network part,
`matplotlib` to complete the drawing part,
and `pyqt5` to complete the gui part (this is why we did not use `Nuitka`). <br/> 
It was born as a research study tool for a group of high school students,
so it is not perfect, so please give me your advice. <br/>
Updates may stop after the project ends, but forks are welcome, As long as you're not using it for commercial purposes. <br/>
Currently, the overall writing is still in Chinese. <br/>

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
Just follow the instructions and use it.Note:`json` files cannot be read directly and need to be converted to `txt` files using the in-app conversion tool<br/>
我们使用`npz`文件对模型与训练记录进行存储。<br/>
We use `npz` files to store models and training records. <br/>
目前Qt内文字仍为中文，没有英文翻译。<br/>
At present, the text in Qt is still in Chinese and there is no English translation. <br/>
注：v0.2.1以前的版本产生的数据会出现兼容性问题，我们开发了`migratenpz`，不过不尽理想，可以参考使用。<br/>
Note: Data generated before v0.2.1 may have compatibility issues. We have developed 'migratepz',
but it is not ideal and can be used as a reference. <br/>
## 3.更新历史 update history
* [点此处查看历史 Historys:Click Here.](history.md)
---
(*YuxuanYang1*,2026.11.28)
