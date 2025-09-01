import pandas as pd
from enum import Enum
import random
import numpy
import pathlib
from scipy.ndimage import uniform_filter1d

PATH = str(pathlib.Path(__file__).parent.parent.parent.parent.parent.resolve()) + "/"
DATASETS = ["data/", "data2/"]
ENVS = ["apb", "blauesWunder", "forest", "grosserGarten", "river"]
FILES = ["AE7690DA2261465D", "FA502A0C98EB81F1", "E686217463368857"]
RSSI_MAX = 0
RSSI_MIN = -110
LQI_MAX = 255
LQI_MIN = 0

def preprocessData():
    for env in ENVS:
        for file in FILES:
            for dataset in DATASETS:
                df = pd.read_csv(PATH + dataset + "cleaned_data/" + env + "/" + file + ".csv", sep=',')
                lastrow = []
                # sanity checks
                for index, row in df.iterrows():
                    if len(lastrow) == 0:
                        lastrow = row
                        continue
                    if row["node"] is not lastrow["node"] or row["environment"] is not lastrow["environment"] or row["node"] != file:
                        print(row["node"] + ", " + file)
                        print("ERROR -- node or environment do not match at index:" + str(index))
                        print("in file:" + dataset + "cleaned_data/" + env + "/" + file + ".csv")
                        print( )
                    lastrow = row
                # end sanity
                rssi = numpy.array([float(x.removesuffix("dBm")) for x in df["rssi"]])
                lqi = numpy.array([float(x) for x in df["lqi"].to_list()])

                # normalizing
                normalized_rssi = (rssi - rssi.min()) / (rssi.max() - rssi.min())
                normalized_lqi = (lqi - lqi.min()) / (lqi.max() - lqi.min())

                # smoothing
                smoothed_rssi = uniform_filter1d(normalized_rssi, size=8, axis=0)
                smoothed_lqi = uniform_filter1d(normalized_lqi, size=8, axis=0)


                rssi = numpy.diff(smoothed_rssi, axis=0, prepend=smoothed_rssi[0:1])
                lqi = numpy.diff(smoothed_lqi, axis=0, prepend=smoothed_lqi[0:1])
                #df.drop(df.tail(1).index, inplace=True)
                df["rssi"] = rssi
                df["lqi"] = lqi
                #print((rssi - rssi.min() / rssi.max() - rssi.min())[0:5])
                df.to_csv(PATH + dataset + "preprocessed/" + env + "/" + file + ".csv", index=False)

class Scenario(Enum):
    Environments = 1
    Nodes = 2

class Frame:
    def __init__(self, label: str, scenario: Scenario, data: list[(float, float)]):
        self.label = label
        self.scenario = scenario
        self.data = data

    def getIndexOfLabel(self):
        if self.scenario == Scenario.Environments:
            labels = ENVS
        else:
            labels = FILES
        return labels.index(self.label)
        
def getDataFramesForNode(sender: str, framelength: int = 200, overlap: float = 0.7):
    """
    Datasets for Scenario 1
    Returns list of class Frame for one node.

    sender: str | Sendernode, one of ["Eric", "Vjorald", "Xiao"]
    framelength: int | number of rows in each frame, >0
    overlap: factor of how much the frames overlap
    """
    if framelength <= 0 or overlap < 0 or overlap > 1:
        print("ERROR -- 0 < framelength <= overlap has to be true")
        return []
    if sender not in FILES:
        print("ERROR -- Invalid Sender")
        return []
    ret = list()
    for dataset in DATASETS:
        for env in ENVS:
            df = pd.read_csv(PATH + dataset + "preprocessed/" + env + "/" + sender + ".csv")[["rssi", "lqi"]]
            for i in range(0, len(df.index) - framelength + 1, int(framelength*(1-overlap))):
                data = list()
                rssi = df[i:i+framelength]["rssi"]
                lqi = df[i:i+framelength]["lqi"]
                data = numpy.stack((rssi, lqi), -1)
                frame = Frame(sender, Scenario.Nodes, data)
                ret.append(frame)
    return ret

def getDataFramesForEnvironment(env: str, framelength: int = 200, overlap: float = 0.5):
    """
    Dataset for scenario 2
    Returns list of class Frame for one environment.

    env: str | Environment, one of ["apb", "blauesWunder", "forest", "grosserGarten", "river"]
    framelength: int | number of rows in each frame, >0
    overlap: factor of how much the frames overlap
    """
    if framelength <= 0 or overlap < 0 or overlap > framelength:
        print("ERROR -- 0 < framelength <= overlap has to be true")
        return []
    if env not in ENVS:
        print("ERROR -- Invalid Environment")
        return []
    ret = list()
    for dataset in DATASETS:
        for file in FILES:
            df = pd.read_csv(PATH + dataset + "preprocessed/" + env + "/" + file + ".csv")[["rssi", "lqi"]]
            for i in range(0, len(df.index) - framelength + 1, int(framelength*(1-overlap))):
                data = list()
                rssi = df[i:i+framelength]["rssi"]
                lqi = df[i:i+framelength]["lqi"]
                data = numpy.stack((rssi, lqi), -1)
                frame = Frame(env, Scenario.Environments, data)
                ret.append(frame)
    return ret

def getDataFramesForEnvironmentOneNode(env, node, scenario: Scenario, framelength=200, overlap=0.5):
    if framelength <= 0 or overlap < 0 or overlap > framelength:
        print("ERROR -- 0 < framelength <= overlap has to be true")
        return []
    if env not in ENVS:
        print("ERROR -- Invalid Environment")
        return []
    if node not in FILES:
        print("ERROR -- Invalid Node")
        return []
    ret = list()
    for dataset in DATASETS:
        df = pd.read_csv(PATH + dataset + "preprocessed/" + env + "/" + node + ".csv")[["rssi", "lqi"]]
        for i in range(0, len(df.index) - framelength + 1, int(framelength*(1-overlap))):
            data = list()
            rssi = df[i:i+framelength]["rssi"]
            lqi = df[i:i+framelength]["lqi"]
            data = numpy.stack((rssi, lqi), -1)
            if scenario == Scenario.Environments:
                frame = Frame(env, Scenario.Environments, data)
            else:
                frame = Frame(node, Scenario.Nodes, data)
            ret.append(frame)
    return ret

def getDataForAllEnvironmentsMixed(shuffle = 10,validation_portion = 0.1, test_portion: float = 0.1, framelength: int = 200, overlap: float = 0.5) -> tuple[tuple[list, list], tuple[list, list]]:
    frames = []
    for env in ENVS:
        frames.extend(getDataFramesForEnvironment(env, framelength, overlap))
    for i in range(shuffle):
        random.shuffle(frames)
    data = [frame.data for frame in frames]
    train_data = data[0:int(len(data)*(1-validation_portion-test_portion))]
    validation_data = data[int(len(data)*(1-validation_portion-test_portion)):int(len(data)*(1-test_portion))]
    test_data = data[int(len(data)*(1-test_portion)):]
    labels = [frame.getIndexOfLabel() for frame in frames]
    train_labels = labels[0:int(len(data)*(1-validation_portion-test_portion))]
    validation_labels = labels[int(len(data)*(1-validation_portion-test_portion)):int(len(data)*(1-test_portion))]
    test_labels = labels[int(len(data)*(1-test_portion)):]
    return ((numpy.array(train_data), numpy.array(train_labels)), (numpy.array(validation_data), numpy.array(validation_labels)), (numpy.array(test_data), numpy.array(test_labels)))
    
def getDataForAllNodesMixed(shuffle = 10, validation_portion = 0.1, test_portion: float = 0.1, framelength: int = 200, overlap: float = 0.7) -> tuple[tuple[list, list], tuple[list, list], tuple[list, list]]:
    frames = []
    for node in FILES:
        frames.extend(getDataFramesForNode(node, framelength, overlap))
    for i in range(shuffle):
        random.shuffle(frames)
    data = [frame.data for frame in frames]
    train_data = data[0:int(len(data)*(1-validation_portion-test_portion))]
    validation_data = data[int(len(data)*(1-validation_portion-test_portion)):int(len(data)*(1-test_portion))]
    test_data = data[int(len(data)*(1-test_portion)):]
    labels = [frame.getIndexOfLabel() for frame in frames]
    train_labels = labels[0:int(len(data)*(1-validation_portion-test_portion))]
    validation_labels = labels[int(len(data)*(1-validation_portion-test_portion)):int(len(data)*(1-test_portion))]
    test_labels = labels[int(len(data)*(1-test_portion)):]
    return ((numpy.array(train_data), numpy.array(train_labels)), (numpy.array(validation_data), numpy.array(validation_labels)), (numpy.array(test_data), numpy.array(test_labels)))

def getDataForAllEnvironments_ValidationNode(validationNode, shuffle = 10,validation_portion = 0.1, framelength: int = 200, overlap: float = 0.5) -> tuple[tuple[list, list], tuple[list, list]]:
    if validationNode not in FILES:
        print(f"ERROR --- Node: {validationNode} is invalid as a node")
    frames = []
    test_frames = []
    for env in ENVS:
        #gen train data
        for node in FILES:
            if node == validationNode:
                continue
            frames.extend(getDataFramesForEnvironmentOneNode(env, node, Scenario.Environments, framelength, overlap))
        #test data
        test_frames.extend(getDataFramesForEnvironmentOneNode(env, validationNode, Scenario.Environments, framelength, overlap))

    for i in range(shuffle):
        random.shuffle(frames)
        random.shuffle(test_frames)
    data = [frame.data for frame in frames]
    train_data = data[0:int(len(data)*(1-validation_portion))]
    validation_data = data[int(len(data)*(1-validation_portion)):]
    labels = [frame.getIndexOfLabel() for frame in frames]
    train_labels = labels[0:int(len(data)*(1-validation_portion))]
    validation_labels = labels[int(len(data)*(1-validation_portion)):]
    
    test_data = [frame.data for frame in test_frames]
    test_labels = [frame.getIndexOfLabel() for frame in test_frames]
    return ((numpy.array(train_data), numpy.array(train_labels)), (numpy.array(validation_data), numpy.array(validation_labels)), (numpy.array(test_data), numpy.array(test_labels)))

def getDataForAllNodes_ValidationEnv(validationEnv, shuffle = 10,validation_portion = 0.1, framelength: int = 200, overlap: float = 0.5) -> tuple[tuple[list, list], tuple[list, list]]:
    if validationEnv not in FILES:
        print(f"ERROR --- Node: {validationEnv} is invalid as a node")
    frames = []
    test_frames = []
    for node in FILES:
        #gen train data
        for env in ENVS:
            if env == validationEnv:
                continue
            frames.extend(getDataFramesForEnvironmentOneNode(env, node, Scenario.Nodes, framelength, overlap))
        #test data
        test_frames.extend(getDataFramesForEnvironmentOneNode(validationEnv, node, Scenario.Nodes, framelength, overlap))

    for i in range(shuffle):
        random.shuffle(frames)
        random.shuffle(test_frames)
    data = [frame.data for frame in frames]
    train_data = data[0:int(len(data)*(1-validation_portion))]
    validation_data = data[int(len(data)*(1-validation_portion)):]
    labels = [frame.getIndexOfLabel() for frame in frames]
    train_labels = labels[0:int(len(data)*(1-validation_portion))]
    validation_labels = labels[int(len(data)*(1-validation_portion)):]
    
    test_data = [frame.data for frame in test_frames]
    test_labels = [frame.getIndexOfLabel() for frame in test_frames]
    return ((numpy.array(train_data), numpy.array(train_labels)), (numpy.array(validation_data), numpy.array(validation_labels)), (numpy.array(test_data), numpy.array(test_labels)))


if __name__ == "__main__":
    preprocessData()
