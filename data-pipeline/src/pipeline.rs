use polars::prelude::*;
use crate::{
    PipelineError,
    loader,
    transforms,
};

pub trait DataPipeline {
    type Output;
    fn run(&self) -> Result<Self::Output, PipelineError>;
}

pub struct RetailPipeline {
    pub path_2009: String,
    pub path_2010: String,
    pub transactions_out: String,
    pub costomers_out: String,
}

impl DataPipeline for RetailPipeline {
    type Output = (DataFrame, DataFrame);

    fn run(&self) -> Result<(DataFrame, DataFrame), PipelineError> {
        // Load
        let raw = loader::load_raw(&self.path_2009, &self.path_2010)?;
        // Clean
        let cleaned = transforms::drop_missing_customers(raw);
        let cleaned = transforms::filter_valid_transactions(cleaned);
        let cleaned = transforms::trim_descriptions(cleaned);
        // Feature engineering
        let featured = transforms::add_revenue(cleaned);
        let featured = transforms::extract_date_features(featured);
        // Collect transaction-level frame
        let transactions: DataFrame = featured.collect()?;
        // Build costomer aggregation
        let customers = transforms::build_customer_features(
            transactions.clone().lazy()
        )?;
        //Export both to Parquet
        loader::export_parquet(
            transactions.clone(), 
            &self.transactions_out,
        )?;
        loader::export_parquet(
            customers.clone(),
            &self.costomers_out,
        )?;

        Ok((transactions, customers))
    }
}