                        hue="Metrics",
                        palette=[
                            "#4c72b0",
                            "#dd8452",
                            "#55a868",
                            "#c44e52",
                        ],
                        edgecolor="black",
                        ax=ax_comp,
                    )
                    ax_comp.set_ylim(0, 1.1)
                    ax_comp.set_ylabel("Mean Score")
                    ax_comp.set_xlabel("Classifier Model")
                    ax_comp.set_title(
                        "Comparative Performance Analysis Across ML Models",
                        fontsize=14,
                        pad=10,
                    )

                    st.pyplot(fig_comp)
                    plt.close(fig_comp)

                    # ---------------------------------------------------------
                    # 6. BEST FITTED MODEL SELECTION DISPLAY
                    # ---------------------------------------------------------
                    st.markdown("---")
                    st.header("🏆 Best Fitted Model Selection")

                    best_model_row = df_results.sort_values(
                        by=["ROC-AUC", "F1-Score"], ascending=False
                    ).iloc[0]
                    best_model_name = best_model_row["Model"]
                    st.success(
                        f"**Recommended Best Model for Your Dataset:** `{best_model_name}`\n\n"
                        f"- **F1-Score:** `{best_model_row['F1-Score']:.4f}`\n"
                        f"- **Accuracy:** `{best_model_row['Accuracy']:.4f}`\n"
                        f"- **Precision:** `{best_model_row['Precision']:.4f}`\n"
                        f"- **Recall:** `{best_model_row['Recall']:.4f}`\n"
                        f"- **ROC-AUC Score:** `{best_model_row['ROC-AUC'] if not np.isnan(best_model_row['ROC-AUC']) else 'N/A'}`"
                    )

                    st.subheader("Summary Performance Table")
                    st.dataframe(
                        df_results.style.highlight_max(
                            axis=0, color="lightgreen"
                        )
                    )

                    # ---------------------------------------------------------
                    # 7. BATCH PREDICTIONS & CSV EXPORT
                    # ---------------------------------------------------------
                    st.markdown("---")
                    st.header("📋 Batch Patient Predictions Output")

                    best_fitted_obj = models[best_model_name][0]
                    use_scaled = models[best_model_name][1]
                    X_input = scaler.transform(X) if use_scaled else X

                    preds = best_fitted_obj.predict(X_input)
                    probs = (
                        best_fitted_obj.predict_proba(X_input)
                        if hasattr(best_fitted_obj, "predict_proba")
                        else None
                    )

                    results_df = raw_df.copy()
                    results_df["Model Prediction"] = le.inverse_transform(
                        preds
                    )

                    if probs is not None and len(unique_classes) == 2:
                        results_df["Positive Class Probability (%)"] = (
                            np.round(probs[:, 1] * 100, 2)
                        )

                    st.dataframe(results_df.head(10))

                    csv_buffer = io.StringIO()
                    results_df.to_csv(csv_buffer, index=False)
                    st.download_button(
                        label="📥 Download Predictions CSV",
                        data=csv_buffer.getvalue(),
                        file_name="breast_cancer_predictions.csv",
                        mime="text/csv",
                    )

        except Exception as e:
            st.error(f"Error processing the file: {e}")
