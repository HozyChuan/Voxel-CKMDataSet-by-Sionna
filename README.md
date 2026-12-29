# Voxel-CKMDataSet-by-Sionna

Generate 3D channel knowledge maps (CKMs) from Mitsuba scenes with Sionna RT 0.19.2. The batch script saves raw channel gains in dB and normalized voxel grids for each transmitter.

**[中文教程 · Sionna RT 实战：从一条传播路径到三维信道知识地图](docs/SIONNA.md)**

从内置场景验证首径时延，绘制信道冲激响应和覆盖图，再用 Blender 导入自定义场景，生成并检查三维体素数据。

# Requirements

For the batch script, keep the XML file exported from Blender together with the mesh files it references.

- Sionna v0.19.2  
  [https://github.com/NVlabs/sionna](https://github.com/NVlabs/sionna)
- Blender 3  
  [https://www.blender.org/download/](https://www.blender.org/download/)
- Blender-OSM Add-on  
  [https://github.com/vvoovv/blender-osm](https://github.com/vvoovv/blender-osm)
- Mitsuba Blender Add-on  
  [https://github.com/mitsuba-renderer/mitsuba-blender](https://github.com/mitsuba-renderer/mitsuba-blender)
- Optional: Jupyter Notebook/Lab for interactive visualization  
  [https://jupyter.org](https://jupyter.org)

For more details you can watch the tutorial: [https://youtu.be/7xHLDxUaQ7c?si=F32x5dASB2p-xxlP](https://youtu.be/7xHLDxUaQ7c?si=F32x5dASB2p-xxlP)

# Example results
Voxel representation:

<img width="400" height="400" alt="image" src="https://github.com/user-attachments/assets/de498d8e-d295-43b1-b67a-3e4fc3efe403" />

Horizon-slice map:

<img width="400" height="400" alt="image" src="https://github.com/user-attachments/assets/dde8a174-2324-4d62-971e-aa58c463deaf" />

Numpy:

Shape：（64，64，64）  
Type：float32  
- -92.676381164556/8  
- -92.06422424316406  
- -91.89424133300781  
- -82.52721405029297  
- -83.426686425/8125  
- -83.41709899902344  
- -78.32896423339844  
- -89.618865966/9682  
......
