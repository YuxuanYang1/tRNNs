# tRNNs
原名JYPProgram_Simulated-neural-network。<br/>
一些模拟神经网络。<br/>
库依赖：`numpy` `pyqt5` `matplotlib`。[depends](docus/depends.md)<br/>
目前维护分支为[maintaining](https://github.com/YuxuanYang1/tRNNs/tree/maintaining)，[main](https://github.com/YuxuanYang1/tRNNs/tree/main)不一定是最新分支，但一般是最新稳定分支

## 0.介绍
这个项目主体由`python3.8`写成，使用`numpy`完成模拟神经网络部分，使用`matplotlib`完成绘图部分，
使用`pyqt5`完成gui部分（这也是我们没有使用`Nuitka`进行打包的原因）。<br/>
它是作为一群高中生的研究性学习工具诞生的，所以不尽完善，敬请指教。<br/>
项目结束后，或将停止更新，不过欢迎fork，只要你不是用于商业用途。<br/>
目前整体仍由中文写成。<br/>

### blom 逻辑门模拟神经网络实验
支持训练AND、OR、XOR门，可以调节层数，学习率等超参数。<br/>
### encm 英文单词生成神经网络实验
我们使用CharRNN结构，以[names.txt](samples/names.txt)为样本集，训练模型探索英文单词构成方式<br/>
### pmm 古诗生成神经网络实验
与ecnm共用底层结构，以[poems.txt](samples/poems.txt)为样本集，训练古诗构成方式<br/>

## 1.开始
### 直接使用源代码
[main.py](trnns-pyqt5/main.py)为主入口，向终端输入:<br/>
```bash
python main.py
```
“python”可根据下载的`python`版本改为`python3`/`python3.14`等。<br/>

### 使用`release`中的打包文件
下载对应压缩包后解压压缩包中的全部文件。<br/>
由于使用`pyinstaller`打包，可能会有误报毒的情况发生。<br/>

### 使用时按照提示使用即可。注意：`json`文件不能直接读取，需要使用应用内转换工具转为`txt`文件
我们使用`npz`文件对模型与训练记录进行存储。<br/>
目前Qt内文字仍为中文，没有英文翻译。<br/>
注：v0.2.1以前的版本产生的数据会出现结构兼容性问题，我们开发了`migratenpz.py`，不过不尽理想，可以参考使用。<br/>

## 2.更新历史
[点击此处查看历史](docus/history.md)

## 3.致谢
[感谢以下做出贡献的作者：](docus/contributors.md)

(*YuxuanYang1*,2026.12.26)
