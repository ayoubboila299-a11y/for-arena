local txd, dff
addEventHandler('onClientResourceStart', resourceRoot, function()
    txd = engineLoadTXD('wmyri.txd')
    if not txd or not engineImportTXD(txd, 98) then
        outputDebugString('[Jason GTA6 ID98] Failed to import TXD', 1)
        return
    end
    dff = engineLoadDFF('wmyri.dff', 0)
    if not dff or not engineReplaceModel(dff, 98) then
        outputDebugString('[Jason GTA6 ID98] Failed to replace DFF', 1)
    end
end)
addEventHandler('onClientResourceStop', resourceRoot, function() engineRestoreModel(98) end)
