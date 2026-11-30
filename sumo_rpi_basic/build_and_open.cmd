@echo off
setlocal
cd /d "%~dp0"

set "NETCONVERT_EXE="
set "SUMOGUI_EXE="

where netconvert.exe >nul 2>nul
if not errorlevel 1 set "NETCONVERT_EXE=netconvert.exe"

where sumo-gui.exe >nul 2>nul
if not errorlevel 1 set "SUMOGUI_EXE=sumo-gui.exe"

if not defined NETCONVERT_EXE if defined SUMO_HOME if exist "%SUMO_HOME%\bin\netconvert.exe" set "NETCONVERT_EXE=%SUMO_HOME%\bin\netconvert.exe"
if not defined SUMOGUI_EXE if defined SUMO_HOME if exist "%SUMO_HOME%\bin\sumo-gui.exe" set "SUMOGUI_EXE=%SUMO_HOME%\bin\sumo-gui.exe"

if not defined NETCONVERT_EXE if exist "C:\Program Files (x86)\Eclipse\Sumo\bin\netconvert.exe" set "NETCONVERT_EXE=C:\Program Files (x86)\Eclipse\Sumo\bin\netconvert.exe"
if not defined SUMOGUI_EXE if exist "C:\Program Files (x86)\Eclipse\Sumo\bin\sumo-gui.exe" set "SUMOGUI_EXE=C:\Program Files (x86)\Eclipse\Sumo\bin\sumo-gui.exe"

if not defined NETCONVERT_EXE if exist "C:\Program Files\Eclipse\Sumo\bin\netconvert.exe" set "NETCONVERT_EXE=C:\Program Files\Eclipse\Sumo\bin\netconvert.exe"
if not defined SUMOGUI_EXE if exist "C:\Program Files\Eclipse\Sumo\bin\sumo-gui.exe" set "SUMOGUI_EXE=C:\Program Files\Eclipse\Sumo\bin\sumo-gui.exe"

if not defined NETCONVERT_EXE (
    echo ERROR: netconvert.exe was not found.
    echo Set SUMO_HOME or add the SUMO bin directory to PATH, then run this file again.
    pause
    exit /b 1
)

echo Building the RPi road network...
"%NETCONVERT_EXE%" --node-files nodes.nod.xml --edge-files edges.edg.xml --output-file rpi_road.net.xml
if errorlevel 1 (
    echo ERROR: SUMO could not build the road network.
    pause
    exit /b 1
)

echo Network created successfully: rpi_road.net.xml

if defined SUMOGUI_EXE (
    echo Opening the scenario in SUMO-GUI...
    start "" "%SUMOGUI_EXE%" -c Configuration.sumo.cfg
) else (
    echo SUMO-GUI was not found, but the network was created successfully.
)

endlocal
