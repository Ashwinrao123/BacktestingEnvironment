
def run_edb_signal_for_tickerlist(tickerlist: pd.DataFrame, start_date: str, end_date: str):
    data = []

    for ric in tickerlist['ric']:
        query = f'edb_signal("{{ric}}", "PNL", "Call,100,3m,14d,SVRDH,1,vega", "", "", 0, 0, "notional", 0, 1 ) /1000'
        try:
            series = python_tsdb(query.replace("{ric}", ric), start_date, end_date, use_rt=False)

            # Convert to long format
            df = pd.DataFrame({'date': series.index, 'pnl': series.values})
            df['ric'] = ric
            data.append(df)

        except Exception as e:
            print(f"Error fetching data for {ric}: {e}")
            continue

    return pd.concat(data, axis=0).reset_index(drop=True)

def save_to_parquet(df: pd.DataFrame, output_path='data/edb_pnl.parquet'):
    df.to_parquet(output_path, index=False)
    print(f"Saved {len(df)} rows to {output_path}")
