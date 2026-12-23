                    # ROC curve
                    st.subheader("ROC Curve")
                    fpr, tpr, _ = roc_curve(y_test, y_test_prob)
                    fig_roc, ax_roc = plt.subplots(figsize=(6, 4.5))
                    ax_roc.plot(fpr, tpr, lw=2, label=f"AUC = {test_metrics['ROC-AUC']:.4f}")
                    ax_roc.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Chance")
                    ax_roc.set_xlabel("False Positive Rate")
                    ax_roc.set_ylabel("True Positive Rate")
                    ax_roc.set_title("Final Independent Test ROC Curve")
                    ax_roc.legend(loc="lower right")
                    ax_roc.grid(alpha=0.3)
                    st.pyplot(fig_roc)
                    plt.close(fig_roc)

                    # Download experiment outputs.
                    st.subheader("Experiment results")
                    outer_download = outer_df.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        "⬇️ Download outer-fold CV results (CSV)",
                        data=outer_download,
                        file_name="nested_cross_validation_results.csv",
                        mime="text/csv",
                    )
                    test_download = pd.DataFrame(
                        [{"Selected model": selected_model_name, **test_metrics, "Best parameters": str(final_search.best_params_)}]
                    ).to_csv(index=False).encode("utf-8")
                    st.download_button(
                        "⬇️ Download final hold-out test results (CSV)",
                        data=test_download,
                        file_name="final_holdout_test_results.csv",
                        mime="text/csv",
                    )

                    # Batch prediction on the uploaded feature records.
                    # This is a demonstration output, not an evaluation metric.
                    st.markdown("---")
                    st.header("4. Batch Dataset Predictions")
                    st.caption(
                        "Predictions below are generated for the uploaded records as a demonstration. "
                        "They are not independent performance estimates and must not replace hold-out test results."
                    )
                    batch_predictions = final_model.predict(X)
                    batch_probabilities = final_model.predict_proba(X)[:, 1]
                    batch_df = raw_df.loc[data.index].copy()
                    batch_df["Model Prediction"] = [
