# tRNNs
原名JYPProgram_Simulated-neural-network。

一些模拟神经网络。

库依赖：`numpy` `pyqt5` `matplotlib`。[depends](docus/depends.md)

目前维护分支为[maintaining](https://github.com/YuxuanYang1/tRNNs/tree/maintaining)，[main](https://github.com/YuxuanYang1/tRNNs/tree/main)不一定是最新分支，但一般是最新稳定分支

## 介绍
这个项目主体由`python3.8`写成，使用`numpy`完成模拟神经网络部分，使用`matplotlib`完成绘图部分，
使用`pyqt5`完成gui部分（这也是我们没有使用`Nuitka`进行打包的原因）。

它是作为一群高中生的研究性学习工具诞生的，所以不尽完善，敬请指教。

项目结束后，或将停止更新，不过欢迎fork，只要你不是用于商业用途。

目前整体仍由中文写成。

### 主界面：存于[trnns-pyqt5文件夹](trnns-pyqt5)，[main.py](trnns-pyqt5/main.py)为主入口
#### blom 逻辑门模拟神经网络实验
这个模拟神经网络能够通过训练掌握逻辑门运算

支持训练AND、OR、XOR门，可以调节层数，学习率等超参数。

#### encm 英文单词生成神经网络实验
我们使用CharRNN结构，以[names.txt](samples/names.txt)为样本集，训练模型探索英文单词构成方式

#### pmm 古诗生成神经网络实验
与ecnm共用底层结构，以[poems.txt](samples/poems.txt)为样本集，训练古诗构成方式

### 其它工具
#### 文件夹结构迁移[migratenpz.py](shell-tools/migratenpz.py)
将文件存入`旧训练数据`文件夹，它会尝试适配新版本结构（详见`兼容新问题`）

#### npz转csv文件[npz-to-csv.py](shell-tools/npz-to-csv.py)
能够将指定npz文件转为csv表格，需要提供相对文件路径

## 开始
### 直接使用源代码
[main.py](trnns-pyqt5/main.py)为主入口，向终端输入:
```bash
cd trnns-pyqt5
python main.py
```
“python”可根据下载的`python`版本改为`python3`/`python3.14`等。

### 使用`release`中的打包文件
下载对应压缩包后解压压缩包中的全部文件，点开应用使用即可。

由于使用`pyinstaller`打包，可能会有误报毒的情况发生。

### 使用时按照提示使用即可。注意：`json`文件不能直接读取，需要使用应用内转换工具（在`古诗词生成模块`中）转为`txt`文件
我们使用`npz`文件对模型与训练记录进行存储。

目前Qt内文字仍为中文，没有英文翻译。

## 兼容性问题
- v0.2.1以前的版本文件转为v0.2.1时产生的数据会出现文件夹结构兼容性问题，我们开发了[migratenpz.py](shell-tools/migratenpz.py)，不过不尽理想，可以参考使用。
- v0.2.1的encm训练数据npz不能在v0.2.2中使用。

## 更新历史
[点击此处查看历史](docus/history.md)

## 致谢
[感谢做出贡献的作者](docus/contributors.md)
