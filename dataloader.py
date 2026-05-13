import pandas as pd
from sklearn.preprocessing import LabelEncoder, OneHotEncoder

def read_data(file_path):
    with open(file_path, 'r') as file:
        data = pd.read_csv(file)
        return data

def copy_data(data, new_file_path):
    data.to_csv(new_file_path, index=False)

def get_data_summary(data):
    print("Data Summary:")
    print("-------------Shape of the data-------------------")
    print(data.shape)
    print("-------------Columns of the data-------------------")
    print(data.columns)
    print("-------------Info of the data-------------------")
    print(data.info())
    print("-------------Describe of the data-------------------")
    print(data.describe())
    print("-------------Null values in the data-------------------")
    print(data.isnull().sum())
    print("-------------Duplicated values in the data-------------------")
    print(data.duplicated().sum())
    print("-------------Unique values in the data-------------------")
    print(data.nunique())

def one_hot_encode(data, column_name, *, sparse_output=False):
    """Fit OneHotEncoder on one categorical column and append dummy columns (same index as data)."""
    X = data[[column_name]]
    encoder = OneHotEncoder(sparse_output=sparse_output)
    encoded = encoder.fit_transform(X)
    if hasattr(encoded, "toarray"):
        encoded = encoded.toarray()
    encoded_df = pd.DataFrame(
        encoded,
        columns=encoder.get_feature_names_out([column_name]),
        index=data.index,
    )
    data = data.drop(column_name, axis=1)
    return pd.concat([data, encoded_df], axis=1)


def label_encode(data, column_name, *, output_column=None):
    """Fit LabelEncoder on one categorical column and add integer codes in output_column."""
    out_column = output_column if output_column is not None else f"{column_name}_label_encoded"
    encoder = LabelEncoder()
    out = data.copy()
    out[out_column] = encoder.fit_transform(data[column_name])
    return out

def encode_data(data):
    data = one_hot_encode(data, 'education_level')
    data = label_encode(data, 'company_size', output_column='company_size')
    data = one_hot_encode(data, 'job_title')
    data = one_hot_encode(data, 'industry')
    data = one_hot_encode(data, 'location')
    data = one_hot_encode(data,"remote_work")
    return data

if __name__ == "__main__":
    data = read_data('data/raw/job_salary_prediction_dataset.csv')
    print("[debug] columns (raw):", list(data.columns))
    data = encode_data(data)
    print("[debug] columns (after encode):", list(data.columns))

