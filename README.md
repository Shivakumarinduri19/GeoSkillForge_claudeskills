# Map Composition

### Open-source AI Cartography Skill for GIS and Remote Sensing

Map Composition is an AI agent skill designed to help GIS professionals, remote sensing researchers and students create professional cartographic layouts.

## Features

- Map image analysis
- Cartographic design evaluation
- Typography recommendations
- Legend optimization
- Color palette recommendations
- Professional map composition
- Scalable workflow for professional cartographic production

## Supported Inputs

- PNG
- JPG
- JPEG

## Planned Features

- Automatic map redesign
- GeoTIFF support
- GeoJSON support
- Shapefile support
- QGIS integration
- Scientific publication layouts
- Web service API for programmatic access

## Installation

Download or clone this repository and install the skill in a compatible Agent Skills environment.

## License

MIT License

## Publication Status

Published on GitHub: https://github.com/Shivakumarinduri19/geoskills/tree/main/map-composition

## Usage Examples

1. **Basic Analysis**:
   ```bash
   python analyze_map.py path/to/map.png
   ```

2. **Detailed Analysis with Output File**:
   ```bash
   python analyze_map.py path/to/map.png --output map_analysis.json
   ```

3. **Batch Processing**:
   ```bash
   for map in examples/input/*.png; do
     python analyze_map.py "$map" --output "analysis_$(basename "$map" .png).json"
   done
   ```
