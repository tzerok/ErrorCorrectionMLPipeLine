import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

class Chart:
    @staticmethod
    def visualize_deequ_output(metrics_json, filepath):
        if metrics_json:
            metrics_df = pd.json_normalize(metrics_json)
            metrics_df['status'] = metrics_df['value'].apply(lambda x: 'Passed' if x == 1.0 else 'Failed')
            metrics_df['instance_name'] = metrics_df['instance'] + ' - ' + metrics_df['name']

            sns.set(style="whitegrid")
            plt.figure(figsize=(14, 8))

            sns.barplot(
                x='instance_name', y='value',
                data=metrics_df,
                hue='status',
                width=0.5,
                palette={'Passed': 'green', 'Failed': 'red'},
                legend=False
            )
            
            plt.xlabel('Check Name')
            plt.ylabel('Value')
            plt.title('Distribution of Deequ Check Values with Conditional Colors')
            plt.xticks(rotation=90)
            plt.tight_layout()

            plt.savefig(filepath)
            plt.close()

    @staticmethod
    def visualize_statistic_output(statistics_check, filepath):
        if statistics_check:
            checks = []
            values = []

            for column, checks_dict in statistics_check.items():
                for check_name, status in checks_dict.items():
                    checks.append(f"{column} - {check_name}")
                    values.append(1 if status else 0)

            plt.figure(figsize=(10, 6))
            plt.barh(checks, values, color=['green' if value else "red" for value in values])
            plt.xlabel('Check Status')
            plt.title('Statistics Check Results')
            plt.xticks([0, 1], ['Fail', 'Pass'])
            plt.tight_layout()

            plt.savefig(filepath)
            plt.close()