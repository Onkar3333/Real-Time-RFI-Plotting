import requests
import numpy as np
import pyqtgraph as pg
from PyQt5.QtWidgets import QApplication, QMainWindow, QVBoxLayout, QWidget
from PyQt5.QtCore import QTimer

class PlotWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Real-time Data Plot")
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        self.layout = QVBoxLayout()
        self.central_widget.setLayout(self.layout)
        
        self.plot_widget = pg.PlotWidget()
        self.layout.addWidget(self.plot_widget)

        self.timer = QTimer()
        self.timer.timeout.connect(self.update_plot_and_fetch)
        self.timer.start(3000)  # Fetch data and update plot every 3 seconds

        self.antennas = ['C03','C12','C00','C09','C02','C01','C00','W01','C11','C14','C13','C10','W02','W03','W04',
                         'W05','E02','E03','C05','C06','E04','E05','E06','C08','W06','S01','S02','S03','S04','S06']
        self.channels = ['CH1', 'CH2']
        self.base_url = 'http://192.168.8.156/'

        self.last_fetched_data = None

    def fetch_data(self, file_url):
        try:
            response = requests.get(file_url)
            if response.status_code == 200:
                return response.text.strip()  # Treat data as string
            else:
                print(f"Failed to fetch data from {file_url}: Status code {response.status_code}")
                return None
        except Exception as e:
            print(f"Error while fetching data from {file_url}: {e}")
            return None

    def plot_data(self, data):
        print("Data to be plotted:", data)
        columns = data.split()
        if len(columns) >= 12:  # Ensure there are enough columns
            try:
                if(int(columns[4])==0):
                    frequency_start=0
                else:
                    frequency_start = float(columns[4]) / 1000000
                frequency_end = float(columns[5]) / 1000000
                amplitude_values = [float(value) for value in columns[12:]]

                print("Amplitude Values:", amplitude_values)
                
                # Distribute frequency range up to the number of amplitude points
                frequency_range = np.linspace(frequency_start, frequency_end, len(amplitude_values))
                
                print("Frequency Range:", frequency_range)

                print(len(amplitude_values))
                
                self.plot_widget.clear()
                self.plot_widget.plot(frequency_range, amplitude_values, pen='g', connect='all')
            except (ValueError, IndexError) as e:
                print("Error processing line:", columns, "-", e)
        else:
            print("Skipping line:", columns, "- Insufficient columns")

    def update_plot_and_fetch(self):
        for antenna in self.antennas:
            for channel in self.channels:
                file_url = self.base_url + antenna + '_' + channel + '.txt'
                data = self.fetch_data(file_url)
                if data and data != self.last_fetched_data:  # Only plot if new data is fetched
                    # print(f"Data from {file_url}:")
                    # print(data)
                    self.plot_data(data)
                    self.last_fetched_data = data
                    return


if __name__ == "__main__":
    app = QApplication([])
    window = PlotWindow()
    window.show()
   
    app.exec_()
