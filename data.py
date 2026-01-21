import pandas as pd
df = pd.read_csv('house_prices.csv')
sample = df.sample(n=30000, random_state=42)  # Random 30k rows
sample.to_csv('house_price_sample.csv', index=False)